"""Read-only E1-E9 aggregation/figures. Never fits or changes a policy."""
from collections import defaultdict
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import numpy as np
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'src'))
from adaptivehar_part3.data_io import read_json
from adaptivehar_part3.experiments import write_csv,write_json

ROLES=('full','confidence_only','quality_aware');VARIANTS=('baseline','physics','diffusion')
COLORS={'full':'#475569','confidence_only':'#2563eb','quality_aware':'#ea580c'}
KEYS=('model_id','condition_id','subject','strategy_role')
FIELDS=('accuracy','macro_f1','mean_macs','exit1_fraction','exit2_fraction','exit3_fraction','mean_latency_ms',
        'mean_round_p50_ms','mean_round_p95_ms','mean_router_ms','mean_quality_ms','mean_quality_plus_router_ms',
        'macro_f1_change_vs_full','model_mac_saving_fraction','latency_change_ms','latency_saving_fraction')


def aggregate(rows,keys):
    groups=defaultdict(list)
    for r in rows:groups[tuple(r[k] for k in keys)].append(r)
    result=[]
    for key,values in sorted(groups.items()):
        result.append({**dict(zip(keys,key)),'training_seeds':len(values),
            **{f+'_mean':float(np.mean([v[f] for v in values])) for f in FIELDS},
            **{f+'_std':float(np.std([v[f] for v in values],ddof=1)) for f in FIELDS}})
    return result


def summarize(run,target):
    complete=read_json(run/'COMPLETE.json');assert complete['status']=='completed'
    from adaptivehar_part3.repository_support import verify_result_delivery
    verify_result_delivery(run,complete)
    metrics=read_json(run/'metrics.json');timing=read_json(run/'timing_rounds.json');plan=read_json(run/'authorized_plan.json')
    rounds=defaultdict(list)
    for r in timing:rounds[tuple(r[k] for k in KEYS)].append(r)
    merged=[]
    for m in metrics:
        values=rounds[tuple(m[k] for k in KEYS)];assert len(values)==5
        r=dict(m)
        for field in ('mean_latency_ms','mean_router_ms','mean_quality_ms','mean_quality_plus_router_ms'):
            r[field]=float(np.mean([v[field] for v in values]))
        r['mean_round_p50_ms']=float(np.mean([v['p50_latency_ms'] for v in values]))
        r['mean_round_p95_ms']=float(np.mean([v['p95_latency_ms'] for v in values]))
        r['timing_unique_windows_per_round']=64 if r['subject']=='pooled' else 32
        merged.append(r)
    lookup={tuple(r[k] for k in KEYS):r for r in merged}
    for r in merged:
        full=lookup[(r['model_id'],r['condition_id'],r['subject'],'full')]
        r['macro_f1_change_vs_full']=r['macro_f1']-full['macro_f1']
        r['model_mac_saving_fraction']=1-r['mean_macs']/full['mean_macs']
        r['latency_change_ms']=r['mean_latency_ms']-full['mean_latency_ms']
        r['latency_saving_fraction']=1-r['mean_latency_ms']/full['mean_latency_ms']
    target.mkdir(parents=True,exist_ok=False)
    write_json(target/'per_model_condition.json',merged);write_csv(target/'per_model_condition.csv',merged)
    # Equal ten conditions INSIDE each training seed. No repetition treated as a seed.
    seedgroups=defaultdict(list)
    for r in merged:seedgroups[(r['model_id'],r['variant'],r['training_seed'],r['subject'],r['strategy_role'])].append(r)
    seedrows=[]
    for key,values in sorted(seedgroups.items()):
        assert len(values)==10
        seedrows.append({**dict(zip(('model_id','variant','training_seed','subject','strategy_role'),key)),
            **{f:float(np.mean([v[f] for v in values])) for f in FIELDS}})
    cross=aggregate(merged,('variant','condition_id','subject','strategy_role'))
    overall=aggregate(seedrows,('variant','subject','strategy_role'))
    write_csv(target/'per_training_seed.csv',seedrows);write_csv(target/'cross_seed_conditions.csv',cross)
    write_csv(target/'cross_seed_overall.csv',overall);write_json(target/'cross_seed_overall.json',overall)
    violations=[r for r in merged if r['strategy_role']!='full' and r['macro_f1_change_vs_full']<-.01-1e-12]
    write_json(target/'test_f1_drop_over_001.json',violations)
    if violations:write_csv(target/'test_f1_drop_over_001.csv',violations)
    differences=read_json(run/'prediction_exit_differences.json');models={m['id']:m for m in plan['models']}
    qcomp=[]
    sensor_fields=('max_low_variance_groups','max_stuck_groups','max_zero_group_fraction','max_unchanged_group_fraction','max_fluctuation_rms','max_noise_proxy_rms')
    for model_id in models:
        cc=next(r for r in seedrows if r['model_id']==model_id and r['subject']=='pooled' and r['strategy_role']=='confidence_only')
        qq=next(r for r in seedrows if r['model_id']==model_id and r['subject']=='pooled' and r['strategy_role']=='quality_aware')
        dd=[r for r in differences if r['model_id']==model_id and r['subject']=='pooled'];cfg=dd[0]['quality_gate_config']
        sensor=any(cfg.get(f) is not None for f in sensor_fields);entropy=cfg.get('max_normalized_entropy') is not None
        qcomp.append({'model_id':model_id,'variant':models[model_id]['variant'],'training_seed':models[model_id]['seed'],
            'gate_category':'sensor_and_entropy' if sensor and entropy else 'sensor_proxy' if sensor else 'entropy_only' if entropy else 'no_extra_gate',
            'q_minus_conf_macro_f1':qq['macro_f1']-cc['macro_f1'],'q_minus_conf_mean_macs':qq['mean_macs']-cc['mean_macs'],
            'q_minus_conf_latency_ms':qq['mean_latency_ms']-cc['mean_latency_ms'],
            'different_predictions':sum(r['different_predictions'] for r in dd),'different_exits':sum(r['different_exits'] for r in dd),
            'condition_window_instances':40640,'quality_config':cfg,
            'attribution_caveat':'Includes confidence-threshold differences; not causal ablation; inactive proxy gates are not evidence of sensor contribution'})
    write_csv(target/'quality_vs_confidence.csv',qcomp);write_json(target/'quality_vs_confidence.json',qcomp)
    diagnostics=read_json(run/'execution_diagnostics.json')
    plots(target,overall,cross)
    lines=['# E1–E9 最终主实验结果','', '仅使用 S101 冻结策略；没有根据本轮结果重选阈值、模型或搜索空间。完整数值均来自已完成正式执行。', '',
        '## 样本与执行','', 'S102/S108 每条件合计4,064窗口，十个固定条件，同一模型三策略共享完全相同窗口/权重。全量共1,097,280次策略—窗口预测，使用真正条件执行的batch128活跃行筛选；提前退出行不进入后续阶段。中间特征索引复用，没有独立三模型。', '',
        '延迟使用原始Batch=1引擎，CPU单线程，无验收观测器；每条骨干/头预热50次、每策略预热50次。计时子集在测试模型执行前固定：seed20261224，S102/S108各32个源窗口，共64个，在十条件/九模型/三策略间配对；每条件五轮随机交错，共86,400次实际计时。它是平衡被试子集，不能当作全量测试时延。', '',
        '下表指标为十条件等权后跨三个训练种子的均值；F1/Accuracy使用全部窗口。量纲：F1及Accuracy为%，MAC为百万。跨种子样本标准差及分被试、逐条件、逐轮数值在CSV/JSON。P50/P95是每轮分位数的平均，不是将所有被试/轮次混合后的分位数。', '',
        '| 实验 | 训练版本 | 策略 | Accuracy % | Macro-F1 % | ΔF1 vs Full pp | M MACs | MAC节省 % |',
        '|---|---|---|---:|---:|---:|---:|---:|']
    pooled=[r for r in overall if r['subject']=='pooled']
    ordered=[next(r for r in pooled if r['variant']==v and r['strategy_role']==s) for v in VARIANTS for s in ROLES]
    for i,r in enumerate(ordered):
        lines.append(f"| E{i+1} | {r['variant']} | {r['strategy_role']} | {r['accuracy_mean']*100:.3f} | {r['macro_f1_mean']*100:.3f} | {r['macro_f1_change_vs_full_mean']*100:+.3f} | {r['mean_macs_mean']/1e6:.6f} | {r['model_mac_saving_fraction_mean']*100:.2f} |")
    lines+=['', '## 真实配对延迟','', '单位ms；相对Full的节省率为各seed、各条件配对节省率的等权平均，负值表示更慢。quality/router均已包含在总延迟，不能再加一次。GPU没有参与。', '',
        '| 实验 | Mean ms | 平均轮P50 ms | 平均轮P95 ms | Router ms | Quality ms | 相对Full延迟节省 % |', '|---|---:|---:|---:|---:|---:|---:|']
    for i,r in enumerate(ordered):
        lines.append(f"| E{i+1} | {r['mean_latency_ms_mean']:.4f} | {r['mean_round_p50_ms_mean']:.4f} | {r['mean_round_p95_ms_mean']:.4f} | {r['mean_router_ms_mean']:.5f} | {r['mean_quality_ms_mean']:.4f} | {r['latency_saving_fraction_mean']*100:+.2f} |")
    lines+=['','## 测试集约束外推','', '验证阶段的0.01约束不是对未见测试条件的保证。本轮所有超过该下降的结果原样保留，未触发返回验证集重选策略。','']
    for role in ROLES[1:]:
        vv=[r for r in violations if r['subject']=='pooled' and r['strategy_role']==role]
        lines.append(f'- {role}：合并S102/S108主口径中，{len(vv)}/90个模型—条件单元的绝对F1下降超过0.01；完整清单见test_f1_drop_over_001.csv/json，含额外分被试诊断。')
        if vv:
            worst=min(vv,key=lambda r:r['macro_f1_change_vs_full']);lines.append(f"  最坏：{worst['model_id']} / {worst['condition_id']}，ΔF1={worst['macro_f1_change_vs_full']*100:.4f}个百分点。")
    lines+=['','## Quality与Confidence的差异','', '| 模型 | 门控类别 | ΔF1 Q−C pp | ΔMAC Q−C | Δ延迟 Q−C ms | 不同预测 / 出口数 |', '|---|---|---:|---:|---:|---:|']
    for r in qcomp:
        lines.append(f"| {r['model_id']} | {r['gate_category']} | {r['q_minus_conf_macro_f1']*100:+.4f} | {r['q_minus_conf_mean_macs']:+.2f} | {r['q_minus_conf_latency_ms']:+.4f} | {r['different_predictions']} / {r['different_exits']} |")
    lines+=['', 'sensor_proxy配置也可能在本轮不绑定；不同数为零时不能声称传感器质量有效。Diffusion seed43的已冻结额外门控只有预测熵，其收益/损失不能归因于传感器质量。Physics seed43、Diffusion seed42含低方差门控，同时置信度阈值也与Confidence不同，因此上述比较是冻结策略整体差异，不是严格因果消融。所有门控仅读取信号或模型输出，没有隐藏mask、异常类型/强度、真实类别作为在线输入。', '',
        '## 数值及预算边界','', f"批量数值边界诊断：{sum(r['scalar_boundary_rechecks'] for r in diagnostics)}次固定epsilon=1e-5的单窗口复查，{sum(r['scalar_route_or_prediction_corrections'] for r in diagnostics)}次出口/预测修正；无阈值修改。复查额外工作不是部署路径MACs。全部86,400次计时的预测、出口及MAC均与保存的全量路径一致，否则执行器会中止。", '',
        'MACs为逻辑部署路径的模型估算：Full4,113,280；E1 1,579,040；E2 2,444,000；自适应E3 4,122,720，含沿途分类头。BN/激活/池化/softmax及控制器不计模型MACs；启用的质量检测与Router实际耗时包含于总延迟。批处理耗时不当作逐样本延迟。', '',
        '## 环境与限制','', '环境完整版本、CPU标识、操作系统及代码哈希见执行目录start_manifest.json。Python3.12.7、Keras3.15.1、torch2.14.1+cpu、NumPy1.26.4，既有独立CPU环境；无GPU、WSL2或新增依赖。电源计划和后台负载未控制或修改，随机交错/重复减少顺序偏差但不消除系统干扰。64个计时窗口的尾延迟存在抽样不确定性，不能替代全量/部署硬件结论。', '',
        '只有两个测试被试、三个训练种子，条件来自相同源窗口；不把异常版本、计时重复或种子误当作更多独立被试。搜索空间和验证选择已冻结，本轮没有额外Group Dropout、训练或参数调整。', '',
        '## 文件','', '- 执行目录：每模型predictions.csv、30份预测NPZ、timing_samples.csv；主metrics.csv/json、timing_rounds.csv/json、prediction_exit_differences.json、execution_diagnostics.json。',
        '- 本目录：per_model_condition、per_training_seed、cross_seed_conditions、cross_seed_overall、违反约束清单、Quality差异分析及四类图。',
        '- 原s101_calibration_v2全目录哈希在执行前后核对一致，授权副本仅改变final_test_authorized。未修改组员/上游代码、未push。']
    (target/'FINAL_RESULTS.md').write_text('\n'.join(lines),encoding='utf-8')
    write_json(target/'COMPLETE.json',{'purpose':'derived_final_results_no_policy_selection','source_complete_sha256':hashlib.sha256((run/'COMPLETE.json').read_bytes()).hexdigest(),
        'summary_script_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        'artifacts':{p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(target.iterdir()) if p.is_file()}})


def plots(target,overall,cross):
    os.environ.setdefault('MPLCONFIGDIR',str(ROOT/'.matplotlib-experiments'))
    import matplotlib;matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    rows=[r for r in overall if r['subject']=='pooled'];markers={'baseline':'o','physics':'s','diffusion':'^'}
    fig,axes=plt.subplots(1,2,figsize=(11,4))
    for r in rows:
        for ax,metric in zip(axes,('accuracy','macro_f1')):
            ax.errorbar(r['mean_macs_mean']/1e6,100*r[metric+'_mean'],xerr=r['mean_macs_std']/1e6,yerr=100*r[metric+'_std'],fmt=markers[r['variant']],color=COLORS[r['strategy_role']],capsize=3,label=r['variant']+'/'+r['strategy_role'])
            ax.set(xlabel='Estimated model MACs (millions)',ylabel=metric+' (%) - ALL test windows')
    axes[1].legend(fontsize=6);fig.suptitle('S102/S108: equal ten conditions; mean and SD across 3 training seeds');fig.tight_layout();fig.savefig(target/'performance_compute.png',dpi=180);plt.close(fig)
    conditions=['clean']+[f'{name}_{s}' for name in ('gaussian_noise','missing_burst','sensor_failure') for s in ('mild','mid','severe')]
    fig,axes=plt.subplots(1,3,figsize=(16,4),sharey=True)
    for ax,variant in zip(axes,VARIANTS):
        for role in ROLES:
            selected=[next(r for r in cross if r['variant']==variant and r['subject']=='pooled' and r['strategy_role']==role and r['condition_id']==c) for c in conditions]
            ax.errorbar(np.arange(10),[100*r['macro_f1_mean'] for r in selected],yerr=[100*r['macro_f1_std'] for r in selected],marker='o',markersize=3,color=COLORS[role],label=role,capsize=2)
        ax.set(title=variant,xticks=np.arange(10),xticklabels=[c.replace('gaussian_noise','noise').replace('missing_burst','missing').replace('sensor_failure','failure') for c in conditions],ylabel='Macro-F1 (%) - ALL windows');ax.tick_params(axis='x',rotation=65);ax.legend(fontsize=6)
    fig.suptitle('Robustness on fixed test conditions; error bars = SD across 3 seeds');fig.tight_layout();fig.savefig(target/'robustness.png',dpi=180);plt.close(fig)
    fig,axes=plt.subplots(1,3,figsize=(13,4));x=np.arange(3)
    for ax,field,title in zip(axes,('mean_latency_ms','mean_round_p50_ms','mean_round_p95_ms'),('Mean','Mean round P50','Mean round P95')):
        for j,role in enumerate(ROLES):
            selected=[next(r for r in rows if r['variant']==v and r['strategy_role']==role) for v in VARIANTS]
            ax.bar(x+(j-1)*.25,[r[field+'_mean'] for r in selected],yerr=[r[field+'_std'] for r in selected],width=.24,color=COLORS[role],label=role,capsize=2)
        ax.set(title=title,ylabel='Measured BS1 latency (ms)',xticks=x,xticklabels=VARIANTS);ax.legend(fontsize=6)
    fig.suptitle('FIXED paired timing subset: 32 windows/subject, 10 conditions, 5 rounds; CPU 1 thread');fig.tight_layout();fig.savefig(target/'latency.png',dpi=180);plt.close(fig)
    ordered=[next(r for r in rows if r['variant']==v and r['strategy_role']==s) for v in VARIANTS for s in ROLES]
    fig,ax=plt.subplots(figsize=(12,4));bottom=np.zeros(9)
    for i,color in zip((1,2,3),('#22c55e','#eab308','#64748b')):
        values=np.array([r[f'exit{i}_fraction_mean'] for r in ordered]);ax.bar(np.arange(9),values,bottom=bottom,color=color,label=f'Exit {i}');bottom+=values
    ax.set(xticks=np.arange(9),xticklabels=[r['variant']+'\n'+r['strategy_role'].replace('_',' ') for r in ordered],ylabel='Exit fraction - ALL test windows',ylim=(0,1));ax.tick_params(axis='x',labelsize=7);ax.legend()
    fig.suptitle('Equal conditions and training seeds; Full skips early heads');fig.tight_layout();fig.savefig(target/'exit_distribution.png',dpi=180);plt.close(fig)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--run',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args();summarize(a.run,a.output)
