"""
Deployment benchmarking for EfficientHAR-Lite models.

Three backends (used in priority order):
1. stedgeai CLI (local) — most accurate, requires ST Edge AI Core installed
2. ST Edge AI Developer Cloud REST API — real board benchmarks, requires myST account
   Uses the official stm32ai_dc Python interface from stm32ai-modelzoo-services.
3. Pure Python TFLite analysis — always available, estimates only

Usage:
    from src.deployment.benchmark import BenchmarkRunner
    runner = BenchmarkRunner(backend='auto')
    results = runner.benchmark_experiment('outputs/uci-har_default_att_multi_aug_qat_...')

Cloud usage (requires myST account at https://stedgeai-dc.st.com):
    # Set credentials
    export STEDGEAI_USERNAME='your_email@example.com'
    export STEDGEAI_PASSWORD='your_password'

    # Analyze only (no board needed, gets Flash/RAM/MACC)
    python benchmark.py --backend cloud --cloud-mode analyze

    # Full benchmark on real board (gets inference time too)
    python benchmark.py --backend cloud --cloud-mode benchmark

Important: stedgeai does NOT support dynamic range quantization for MCU deployment.
Dynamic range models are deployed as float32 on STM32. Only full INT8 models
get true integer inference acceleration.
"""

import os
import json
import struct
import shutil
import subprocess
import time
import re
from pathlib import Path
from typing import Dict, Any, Optional, List, Tuple
from dataclasses import dataclass, field, asdict


# ============================================================
# Utilities
# ============================================================

def _create_tflite_interpreter(model_content):
    """Create a TFLite interpreter with XNNPACK fallback.
    
    XNNPACK delegate can fail on certain quantized op patterns
    (e.g. nested attention layers in DualAttention). Falls back
    to built-in ops without default delegates.
    """
    import tensorflow as tf
    interpreter = tf.lite.Interpreter(model_content=model_content)
    try:
        interpreter.allocate_tensors()
    except RuntimeError as e:
        if 'XNNPACK' in str(e):
            interpreter = tf.lite.Interpreter(
                model_content=model_content,
                experimental_op_resolver_type=tf.lite.experimental.OpResolverType.BUILTIN_WITHOUT_DEFAULT_DELEGATES
            )
            interpreter.allocate_tensors()
        else:
            raise
    return interpreter


# ============================================================
# Data classes
# ============================================================

@dataclass
class ModelMetrics:
    """Deployment metrics for a single TFLite model."""
    model_path: str
    model_name: str

    # File-level
    file_size_bytes: int = 0
    file_size_kb: float = 0.0

    # Quantization type detected
    quant_type: str = 'unknown'  # float32, dynamic_range, int8, int8_float_io

    # stedgeai / estimated metrics
    flash_bytes: int = 0         # Total Flash (weights + runtime code)
    ram_bytes: int = 0           # Total RAM (activations + I/O + runtime)
    weights_bytes: int = 0       # Weights only (Flash, read-only)
    activations_bytes: int = 0   # Activations buffer (RAM, read-write)
    macc: int = 0                # Multiply-Accumulate operations

    # Runtime (only from stedgeai validate or cloud benchmark)
    inference_time_ms: float = 0.0
    cycles: int = 0
    cycles_by_macc: int = 0      # Efficiency: cycles per MACC

    # Memory breakdown (from stedgeai)
    total_ram_io_size: int = 0   # I/O buffer size (RAM)
    estimated_library_flash_size: int = 0  # Runtime library Flash footprint
    estimated_library_ram_size: int = 0    # Runtime library RAM footprint

    # External memory usage
    use_external_ram: bool = False
    use_external_flash: bool = False
    internal_ram_consumption: int = 0
    external_ram_consumption: int = 0
    internal_flash_consumption: int = 0
    external_flash_consumption: int = 0

    # MCU context
    target: str = ''             # e.g. 'stm32h7', 'stm32f4'
    board: str = ''              # e.g. 'NUCLEO-H743ZI2'

    # Backend used
    backend: str = 'none'        # tflite_python, stedgeai_cli, stedgeai_cloud

    # Tool version
    cli_version_str: str = ''    # stedgeai version used for analysis

    # stedgeai deployment note
    deployment_note: str = ''

    # Error
    error: str = ''


@dataclass
class ExperimentBenchmark:
    """Benchmark results for a full experiment (all .tflite variants)."""
    experiment_name: str
    experiment_dir: str
    dataset: str = ''
    config: str = ''
    exit_type: str = ''       # single or multi
    models: Dict[str, ModelMetrics] = field(default_factory=dict)


# ============================================================
# Backend 1: Pure Python TFLite analysis (always available)
# ============================================================

class TFLiteAnalyzer:
    """
    Analyze TFLite models using only Python standard library.

    Extracts: file size, quantization type, tensor shapes, operator count.
    Estimates: MACC (from Conv1D/Dense shapes), weights size, activations size.
    """

    @staticmethod
    def analyze(tflite_path: str) -> ModelMetrics:
        """Analyze a .tflite file and return estimated deployment metrics."""
        path = Path(tflite_path)
        metrics = ModelMetrics(
            model_path=str(path),
            model_name=path.stem,
            backend='tflite_python'
        )

        if not path.exists():
            metrics.error = f'File not found: {tflite_path}'
            return metrics

        # File size
        metrics.file_size_bytes = path.stat().st_size
        metrics.file_size_kb = metrics.file_size_bytes / 1024

        # Read the flatbuffer to detect quantization type
        with open(path, 'rb') as f:
            data = f.read()

        metrics.quant_type = TFLiteAnalyzer._detect_quant_type(data)

        # Weights ≈ file size for quantized, file size for float
        metrics.weights_bytes = metrics.file_size_bytes

        # Estimate Flash = weights + estimated runtime overhead
        # Runtime lib is ~15-25KB for STM32 depending on ops used
        runtime_estimate = 20 * 1024  # 20KB estimate
        metrics.flash_bytes = metrics.weights_bytes + runtime_estimate

        # Estimate RAM from tensor metadata if possible
        metrics.activations_bytes = TFLiteAnalyzer._estimate_activations(data)
        metrics.ram_bytes = metrics.activations_bytes + 2048  # runtime RAM ~2KB

        # Estimate MACC from model structure
        metrics.macc = TFLiteAnalyzer._estimate_macc(data)

        # Deployment notes based on quant type
        if metrics.quant_type == 'dynamic_range':
            metrics.deployment_note = (
                'Dynamic range quantization not supported by stedgeai. '
                'Model will be deployed as float32 on STM32.'
            )
        elif metrics.quant_type == 'int8_float_io':
            metrics.deployment_note = (
                'Full int8 quantization with float32 I/O interface. '
                'stedgeai runs inference in int8; only I/O conversion is float.'
            )

        return metrics

    @staticmethod
    def _detect_quant_type(data: bytes) -> str:
        """
        Detect quantization type from TFLite flatbuffer.

        Returns one of:
            'full_int8'       - Both I/O and internal tensors are int8
            'int8_float_io'   - Internal tensors are int8, but I/O is float32
                                (full integer quantization with float fallback I/O)
            'dynamic_range'   - Only weights are quantized, activations are float32
            'float32'         - No quantization
            'unknown'         - Could not determine (e.g. missing tensorflow)
        """
        try:
            import tensorflow as tf
            import numpy as np
            interpreter = _create_tflite_interpreter(data)

            input_details = interpreter.get_input_details()
            output_details = interpreter.get_output_details()

            input_dtype = input_details[0]['dtype'].__name__
            output_dtype = output_details[0]['dtype'].__name__

            if input_dtype == 'int8' and output_dtype == 'int8':
                return 'full_int8'
            elif input_dtype == 'float32' and output_dtype == 'float32':
                # Need to distinguish:
                #   - dynamic_range: only weight tensors have quant params
                #   - int8_float_io: ALL tensors (weights + activations) have quant params
                #
                # Strategy: count quantized vs unquantized non-I/O tensors.
                # Weight tensors are typically constant (is_variable=False) with ndim >= 2.
                # Activation tensors are intermediate computation results.

                tensor_details = interpreter.get_tensor_details()

                # Collect I/O tensor indices to exclude them
                io_indices = set()
                for d in input_details:
                    io_indices.add(d['index'])
                for d in output_details:
                    io_indices.add(d['index'])

                quantized_non_io = 0
                unquantized_non_io = 0

                for t in tensor_details:
                    if t['index'] in io_indices:
                        continue

                    qp = t.get('quantization_parameters', {})
                    scales = qp.get('scales', np.array([]))
                    has_quant = (isinstance(scales, np.ndarray)
                                 and len(scales) > 0
                                 and scales[0] != 0)

                    if has_quant:
                        quantized_non_io += 1
                    else:
                        unquantized_non_io += 1

                total_non_io = quantized_non_io + unquantized_non_io
                if total_non_io == 0:
                    return 'float32'

                quant_ratio = quantized_non_io / total_non_io

                # If most non-I/O tensors are quantized (>70%), this is full int8
                # with float I/O — both weights AND activations are quantized,
                # only the I/O interface is float for convenience.
                # If only a minority are quantized, it's dynamic range
                # (only weights quantized, activations stay float at runtime).
                if quant_ratio > 0.7:
                    return 'int8_float_io'
                elif quantized_non_io > 0:
                    return 'dynamic_range'
                else:
                    return 'float32'
            else:
                return 'int8_float_io'

        except ImportError:
            return 'unknown'
        except Exception:
            return 'unknown'

    @staticmethod
    def _estimate_activations(data: bytes) -> int:
        """Estimate activation buffer size from TFLite model."""
        try:
            import tensorflow as tf
            import numpy as np
            interpreter = _create_tflite_interpreter(data)

            tensor_details = interpreter.get_tensor_details()
            tensor_sizes = []
            for t in tensor_details:
                shape = t.get('shape', [])
                dtype = t.get('dtype', None)
                if shape is not None and len(shape) > 0 and dtype is not None:
                    nbytes = int(np.prod(shape))
                    itemsize = np.dtype(dtype).itemsize
                    nbytes *= itemsize
                    tensor_sizes.append(nbytes)

            if tensor_sizes:
                tensor_sizes.sort(reverse=True)
                # Top 2 concurrent tensors as activation buffer estimate
                return sum(tensor_sizes[:2])
            return 4096

        except (ImportError, Exception):
            return min(len(data) * 2, 64 * 1024)

    @staticmethod
    def _estimate_macc(data: bytes) -> int:
        """Estimate MACC count from TFLite model."""
        try:
            import tensorflow as tf
            import numpy as np
            interpreter = _create_tflite_interpreter(data)

            tensor_details = interpreter.get_tensor_details()
            total_params = 0
            for t in tensor_details:
                shape = t.get('shape', [])
                if shape is not None and len(shape) >= 2:
                    total_params += int(np.prod(shape))

            # Rough estimate: MACC ≈ 2 * total_params for typical CNN
            return total_params * 2

        except (ImportError, Exception):
            return 0


# ============================================================
# Backend 2: stedgeai CLI wrapper
# ============================================================

class STEdgeAICLI:
    """
    Wrapper for the stedgeai command-line tool.

    Requires ST Edge AI Core installed locally.
    Download: https://www.st.com/en/development-tools/stedgeai-core.html

    Usage:
        cli = STEdgeAICLI('/path/to/stedgeai')
        metrics = cli.analyze('model.tflite', target='stm32h7')
    """

    def __init__(self, stedgeai_path: str = None):
        """
        Initialize with path to stedgeai binary.

        Args:
            stedgeai_path: Full path to stedgeai executable.
                           If None, searches PATH and common install locations.
        """
        self.stedgeai_path = stedgeai_path or self._find_stedgeai()
        if not self.stedgeai_path:
            raise FileNotFoundError(
                'stedgeai not found. Install ST Edge AI Core from: '
                'https://www.st.com/en/development-tools/stedgeai-core.html'
            )

    @staticmethod
    def _find_stedgeai() -> Optional[str]:
        """Search for stedgeai binary in PATH and common locations."""
        # Check PATH first
        found = shutil.which('stedgeai')
        if found:
            return found

        # Common install locations
        common_paths = [
            # Linux
            os.path.expanduser('~/STEdgeAI/*/Utilities/linux/stedgeai'),
            '/opt/STEdgeAI/*/Utilities/linux/stedgeai',
            os.path.expanduser('~/ST/STEdgeAI/*/Utilities/linux/stedgeai'),
            # macOS
            '/Applications/ST/STEdgeAI/*/Utilities/macarm/stedgeai',
            # Windows (WSL)
            '/mnt/c/ST/STEdgeAI/*/Utilities/windows/stedgeai.exe',
        ]

        import glob
        for pattern in common_paths:
            matches = glob.glob(pattern)
            if matches:
                # Return newest version
                matches.sort(reverse=True)
                return matches[0]

        return None

    @staticmethod
    def is_available(stedgeai_path: str = None) -> bool:
        """Check if stedgeai CLI is available."""
        try:
            cli = STEdgeAICLI(stedgeai_path)
            result = subprocess.run(
                [cli.stedgeai_path, '--version'],
                capture_output=True, text=True, timeout=10
            )
            return result.returncode == 0
        except (FileNotFoundError, subprocess.TimeoutExpired, Exception):
            return False

    def analyze(
        self,
        tflite_path: str,
        target: str = 'stm32h7',
        workspace: str = None
    ) -> ModelMetrics:
        """
        Run 'stedgeai analyze' on a TFLite model.

        Args:
            tflite_path: Path to .tflite file
            target: STM32 target series (stm32h7, stm32f4, stm32l4, etc.)
            workspace: Temporary workspace directory

        Returns:
            ModelMetrics with Flash, RAM, MACC from stedgeai
        """
        path = Path(tflite_path)
        metrics = ModelMetrics(
            model_path=str(path),
            model_name=path.stem,
            target=target,
            backend='stedgeai_cli'
        )

        if not path.exists():
            metrics.error = f'File not found: {tflite_path}'
            return metrics

        metrics.file_size_bytes = path.stat().st_size
        metrics.file_size_kb = metrics.file_size_bytes / 1024

        # Detect quant type
        metrics.quant_type = TFLiteAnalyzer._detect_quant_type(path.read_bytes())

        if metrics.quant_type == 'dynamic_range':
            metrics.deployment_note = (
                'Dynamic range quantization not supported by stedgeai. '
                'Model will be deployed as float32 on STM32.'
            )
        elif metrics.quant_type == 'int8_float_io':
            metrics.deployment_note = (
                'Full int8 quantization with float32 I/O interface. '
                'stedgeai runs inference in int8; only I/O conversion is float.'
            )

        ws = workspace or str(Path(tflite_path).parent / '.stedgeai_ws')
        out = str(Path(tflite_path).parent / '.stedgeai_output')

        cmd = [
            self.stedgeai_path, 'analyze',
            '-m', str(tflite_path),
            '--target', target,
            '-w', ws,
            '-o', out,
        ]

        try:
            result = subprocess.run(
                cmd, capture_output=True, text=True, timeout=120
            )

            if result.returncode != 0:
                metrics.error = f'stedgeai analyze failed: {result.stderr[:500]}'
                return metrics

            # Parse output
            output = result.stdout + result.stderr
            metrics = self._parse_analyze_output(output, metrics)

        except subprocess.TimeoutExpired:
            metrics.error = 'stedgeai analyze timed out (120s)'
        except Exception as e:
            metrics.error = f'stedgeai analyze error: {str(e)}'
        finally:
            # Cleanup temp dirs
            for d in [ws, out]:
                if os.path.exists(d) and '.stedgeai' in d:
                    shutil.rmtree(d, ignore_errors=True)

        return metrics

    @staticmethod
    def _parse_analyze_output(output: str, metrics: ModelMetrics) -> ModelMetrics:
        """Parse stedgeai analyze text output into metrics."""

        # Extract weights
        m = re.search(r'weights?\s*\(ro\)\s*:\s*([\d,]+)\s*B', output, re.IGNORECASE)
        if m:
            metrics.weights_bytes = int(m.group(1).replace(',', ''))

        # Extract activations
        m = re.search(r'activations?\s*\(rw\)\s*:\s*([\d,]+)\s*B', output, re.IGNORECASE)
        if m:
            metrics.activations_bytes = int(m.group(1).replace(',', ''))

        # Extract MACC
        m = re.search(r'MACCs?\s*:\s*([\d,.]+)\s*([KMG]?)', output, re.IGNORECASE)
        if m:
            val = float(m.group(1).replace(',', ''))
            unit = m.group(2).upper()
            multipliers = {'K': 1e3, 'M': 1e6, 'G': 1e9, '': 1}
            metrics.macc = int(val * multipliers.get(unit, 1))

        # Extract total Flash and RAM from Summary table
        # stedgeai outputs TWO "TOTAL" lines:
        #   1) Memory section table: TOTAL  text  rodata  data  bss  (4 columns)
        #   2) Summary table:        TOTAL  FLASH(ro)  RAM(rw)      (2 columns)
        # We need the LAST match (Summary), not the first (memory section)
        totals = re.findall(r'TOTAL\s+([\d,]+)\s+([\d,]+)', output)
        if totals:
            metrics.flash_bytes = int(totals[-1][0].replace(',', ''))
            metrics.ram_bytes = int(totals[-1][1].replace(',', ''))

        # Alternative: results -> RAM=... WEIGHTS=... MACC=...
        m = re.search(r'RAM=([\d,]+)', output)
        if m and metrics.ram_bytes == 0:
            metrics.activations_bytes = int(m.group(1).replace(',', ''))

        m = re.search(r'WEIGHTS=([\d,]+)', output)
        if m and metrics.weights_bytes == 0:
            metrics.weights_bytes = int(m.group(1).replace(',', ''))

        m = re.search(r'MACC=([\d,]+)', output)
        if m and metrics.macc == 0:
            metrics.macc = int(m.group(1).replace(',', ''))

        m = re.search(r'RT_RAM=([\d,]+)', output)
        if m:
            rt_ram = int(m.group(1).replace(',', ''))
            if metrics.ram_bytes == 0:
                metrics.ram_bytes = metrics.activations_bytes + rt_ram

        m = re.search(r'RT_FLASH=([\d,]+)', output)
        if m:
            rt_flash = int(m.group(1).replace(',', ''))
            if metrics.flash_bytes == 0:
                metrics.flash_bytes = metrics.weights_bytes + rt_flash

        # Extract inference time if present
        m = re.search(r'duration\s*:\s*([\d.]+)\s*ms', output, re.IGNORECASE)
        if m:
            metrics.inference_time_ms = float(m.group(1))

        m = re.search(r'LATENCY=([\d.]+)', output)
        if m:
            metrics.inference_time_ms = float(m.group(1))

        return metrics


# ============================================================
# Backend 3: ST Edge AI Developer Cloud REST API
# Uses the official stm32ai_dc Python interface from
# STMicroelectronics/stm32ai-modelzoo-services
# ============================================================

class STEdgeAICloud:
    """
    Client for ST Edge AI Developer Cloud using the official Python API.

    Uses the stm32ai_dc package (from stm32ai-modelzoo-services) which
    handles SSO authentication, file upload, and benchmark orchestration
    via the REST API at https://stedgeai-dc.st.com.

    Supports two operations:
    - analyze: Get Flash/RAM/MACC estimates (no physical board needed)
    - benchmark: Run on a real STM32 board from ST's board farm

    Requires a free myST account: https://stedgeai-dc.st.com

    Usage:
        cloud = STEdgeAICloud(username='user@email.com', password='...')
        metrics = cloud.benchmark('model.tflite', board='NUCLEO-H743ZI2')

    Environment variables:
        STEDGEAI_USERNAME: myST account email
        STEDGEAI_PASSWORD: myST account password
    """

    def __init__(self, username: str = None, password: str = None):
        """
        Initialize cloud client.

        Credentials can be provided directly or via environment variables:
            STEDGEAI_USERNAME, STEDGEAI_PASSWORD

        The login uses ST's SSO OAuth2 flow through sso.st.com.
        Tokens are cached in ~/.stmai_token for subsequent calls.
        """
        self.username = username or os.environ.get('STEDGEAI_USERNAME', '')
        self.password = password or os.environ.get('STEDGEAI_PASSWORD', '')
        self._stm32ai = None
        self._cloud_backend = None

    @staticmethod
    def is_available() -> bool:
        """Check if cloud credentials are configured."""
        try:
            from src.deployment.stm32ai_dc import CloudBackend
        except ImportError:
            return False

        # Check for credentials in env vars
        has_creds = bool(
            os.environ.get('STEDGEAI_USERNAME')
            and os.environ.get('STEDGEAI_PASSWORD')
        )
        if has_creds:
            return True

        # Check for cached token from previous login
        token_file = Path.home() / '.stmai_token'
        return token_file.exists()

    def _get_stm32ai(self):
        """Lazy-initialize the Stm32Ai client with cloud backend."""
        if self._stm32ai is None:
            from src.deployment.stm32ai_dc import Stm32Ai, CloudBackend

            try:
                self._cloud_backend = CloudBackend(
                    username=self.username,
                    password=self.password,
                )
                self._stm32ai = Stm32Ai(self._cloud_backend)
            except Exception as e:
                raise ConnectionError(
                    f'Failed to connect to ST Edge AI Developer Cloud: {e}\n'
                    f'Make sure your myST credentials are correct.\n'
                    f'Set STEDGEAI_USERNAME and STEDGEAI_PASSWORD env vars, '
                    f'or sign up at https://stedgeai-dc.st.com'
                )

        return self._stm32ai

    def get_boards(self) -> list:
        """List available benchmark boards from ST's board farm."""
        ai = self._get_stm32ai()
        return ai.get_benchmark_boards()

    @staticmethod
    def _unique_cloud_name(path: Path) -> str:
        """
        Derive a unique cloud filename from the local path.

        Different experiments (tiny/default/large) produce identically-named
        .tflite files (e.g. exit1_int8.tflite). The ST cloud uses filename
        as the model key, so uploading without disambiguation causes only the
        first experiment's model to be analyzed/benchmarked.

        Strategy: prefix with the experiment directory name.
        E.g. outputs/uci-har_large_.../tflite/exit1_int8.tflite
             → uci-har_large_att_multi_..._exit1_int8.tflite

        If no parent 'tflite' directory exists, just return the original name.
        """
        if path.parent.name == 'tflite' and path.parent.parent.name:
            exp_name = path.parent.parent.name
            return f'{exp_name}_{path.name}'
        return path.name

    def analyze(
        self,
        tflite_path: str,
        target: str = '',
    ) -> ModelMetrics:
        """
        Analyze model to get Flash/RAM/MACC estimates (no board needed).

        Uses the stedgeai cloud analyze service which runs the stedgeai
        compiler to compute exact memory footprint and MACC count.

        Args:
            tflite_path: Path to .tflite file
            target: Target MCU series string (e.g. 'stm32h7')

        Returns:
            ModelMetrics with accurate Flash, RAM, MACC from stedgeai
        """
        from src.deployment.stm32ai_dc import CliParameters

        path = Path(tflite_path)
        metrics = ModelMetrics(
            model_path=str(path),
            model_name=path.stem,
            target=target,
            backend='stedgeai_cloud'
        )

        if not path.exists():
            metrics.error = f'File not found: {tflite_path}'
            return metrics

        metrics.file_size_bytes = path.stat().st_size
        metrics.file_size_kb = metrics.file_size_bytes / 1024
        metrics.quant_type = TFLiteAnalyzer._detect_quant_type(path.read_bytes())

        try:
            ai = self._get_stm32ai()

            # Derive unique cloud filename to avoid collisions across
            # experiments (e.g. tiny/default/large all have exit1_int8.tflite)
            cloud_name = self._unique_cloud_name(path)

            # Upload model to cloud (with unique name)
            print(f'  Uploading {path.name} as {cloud_name}...')
            cloud_models = [m['name'] for m in ai.list_models()]
            if cloud_name not in cloud_models:
                import shutil, tempfile
                tmp_dir = Path(tempfile.mkdtemp())
                tmp_path = tmp_dir / cloud_name
                shutil.copy2(path, tmp_path)
                ai.upload_model(str(tmp_path))
                shutil.rmtree(tmp_dir, ignore_errors=True)

            # Run analyze
            print(f'  Analyzing {cloud_name}...')
            options = CliParameters(model=cloud_name)
            result = ai.analyze(options)

            # Map AnalyzeResult to ModelMetrics
            metrics.flash_bytes = result.rom_size
            metrics.ram_bytes = result.ram_size
            metrics.weights_bytes = result.weights
            metrics.activations_bytes = result.activations_size
            metrics.macc = result.macc
            metrics.total_ram_io_size = result.total_ram_io_size
            metrics.estimated_library_flash_size = result.estimated_library_flash_size
            metrics.estimated_library_ram_size = result.estimated_library_ram_size
            metrics.cli_version_str = result.cli_version_str

            # Clean up: delete model from cloud
            try:
                ai.delete_model(cloud_name)
                print(f'  Deleted {cloud_name} from cloud')
            except Exception as del_e:
                print(f'  Warning: failed to delete {cloud_name}: {del_e}')

        except Exception as e:
            metrics.error = f'Cloud analyze error: {str(e)}'

        return metrics

    def benchmark(
        self,
        tflite_path: str,
        board: str = 'NUCLEO-H743ZI2',
        target: str = '',
        timeout: int = 600
    ) -> ModelMetrics:
        """
        Upload model and benchmark on a real STM32 board.

        The model is uploaded, compiled, flashed to a real board in ST's
        board farm, and inference time is measured on-device.

        Args:
            tflite_path: Path to .tflite file
            board: Target board name (e.g. 'NUCLEO-H743ZI2', 'NUCLEO-F411RE')
                   Use get_boards() to list available boards.
            target: Target MCU series string (e.g. 'stm32h7')
            timeout: Max seconds to wait for benchmark result (default: 600)

        Returns:
            ModelMetrics with real board measurements including inference time
        """
        from src.deployment.stm32ai_dc import CliParameters

        path = Path(tflite_path)
        metrics = ModelMetrics(
            model_path=str(path),
            model_name=path.stem,
            board=board,
            target=target,
            backend='stedgeai_cloud'
        )

        if not path.exists():
            metrics.error = f'File not found: {tflite_path}'
            return metrics

        metrics.file_size_bytes = path.stat().st_size
        metrics.file_size_kb = metrics.file_size_bytes / 1024
        metrics.quant_type = TFLiteAnalyzer._detect_quant_type(path.read_bytes())

        try:
            ai = self._get_stm32ai()

            # Derive unique cloud filename to avoid collisions across
            # experiments (e.g. tiny/default/large all have exit1_int8.tflite)
            cloud_name = self._unique_cloud_name(path)

            # Upload model to cloud if not already there (with unique name)
            print(f'  Uploading {path.name} as {cloud_name}...')
            cloud_models = [m['name'] for m in ai.list_models()]
            if cloud_name not in cloud_models:
                import shutil, tempfile
                tmp_dir = Path(tempfile.mkdtemp())
                tmp_path = tmp_dir / cloud_name
                shutil.copy2(path, tmp_path)
                ai.upload_model(str(tmp_path))
                shutil.rmtree(tmp_dir, ignore_errors=True)

            # Trigger benchmark on real board
            print(f'  Starting benchmark of {cloud_name} on {board}...')
            options = CliParameters(model=cloud_name)
            result = ai.benchmark(options, board_name=board, timeout=timeout)

            # Map BenchmarkResult → ModelMetrics (capture everything)
            metrics.flash_bytes = result.rom_size
            metrics.ram_bytes = result.ram_size
            metrics.weights_bytes = result.weights
            metrics.activations_bytes = result.activations_size
            metrics.macc = result.macc
            metrics.inference_time_ms = result.duration_ms
            metrics.cycles = result.cycles
            metrics.cycles_by_macc = result.cycles_by_macc
            metrics.total_ram_io_size = result.total_ram_io_size
            metrics.estimated_library_flash_size = result.estimated_library_flash_size
            metrics.estimated_library_ram_size = result.estimated_library_ram_size
            metrics.cli_version_str = result.cli_version_str
            metrics.board = result.device or board

            # External memory usage
            metrics.use_external_ram = result.use_external_ram
            metrics.use_external_flash = result.use_external_flash
            metrics.internal_ram_consumption = result.internal_ram_consumption
            metrics.external_ram_consumption = result.external_ram_consumption
            if hasattr(result, 'internal_flash_consumption'):
                metrics.internal_flash_consumption = result.internal_flash_consumption
                metrics.external_flash_consumption = result.external_flash_consumption

            # Clean up: delete model from cloud
            try:
                ai.delete_model(cloud_name)
                print(f'  Deleted {cloud_name} from cloud')
            except Exception as del_e:
                print(f'  Warning: failed to delete {cloud_name}: {del_e}')

        except ImportError as e:
            metrics.error = (
                f'Missing dependency: {e}. '
                f'Install with: pip install requests marshmallow tqdm'
            )
        except Exception as e:
            metrics.error = f'Cloud benchmark error: {str(e)}'

        return metrics


# ============================================================
# Benchmark Runner — orchestrates everything
# ============================================================

class BenchmarkRunner:
    """
    Run deployment benchmarks across all models in an experiment.

    Automatically selects the best available backend:
    stedgeai CLI > Developer Cloud > pure Python analysis.
    """

    # STM32 target specs for context
    TARGET_SPECS = {
        'stm32h7': {
            'name': 'STM32H743',
            'core': 'Cortex-M7',
            'freq_mhz': 480,
            'flash_kb': 2048,
            'ram_kb': 1024,
            'board': 'NUCLEO-H743ZI2',
        },
        'stm32g4': {
            'name': 'STM32G474',
            'core': 'Cortex-M4',
            'freq_mhz': 170,
            'flash_kb': 512,
            'ram_kb': 128,
            'board': 'NUCLEO-G474RE',
        },
        'stm32f401': {
            'name': 'STM32F401',
            'core': 'Cortex-M4',
            'freq_mhz': 84,
            'flash_kb': 512,
            'ram_kb': 96,
            'board': 'NUCLEO-F401RE',
        },
        'stm32l4': {
            'name': 'STM32L476',
            'core': 'Cortex-M4',
            'freq_mhz': 80,
            'flash_kb': 1024,
            'ram_kb': 128,
            'board': 'NUCLEO-L476RG',
        },
    }

    def __init__(
        self,
        backend: str = 'auto',
        target: str = 'stm32h7',
        stedgeai_path: str = None,
        cloud_mode: str = 'benchmark',
    ):
        """
        Initialize benchmark runner.

        Args:
            backend: 'auto', 'stedgeai', 'cloud', or 'python'
            target: STM32 target series for stedgeai
            stedgeai_path: Path to stedgeai binary (optional)
            cloud_mode: 'benchmark' (real board, default) or 'analyze' (estimates only)
        """
        self.target = target
        self.backend_name = backend
        self.stedgeai_path = stedgeai_path
        self.cloud_mode = cloud_mode

        # Resolve backend
        self._cli = None
        self._cloud = None

        if backend == 'auto':
            if STEdgeAICLI.is_available(stedgeai_path):
                self._cli = STEdgeAICLI(stedgeai_path)
                self.backend_name = 'stedgeai_cli'
                print(f'Using stedgeai CLI: {self._cli.stedgeai_path}')
            elif STEdgeAICloud.is_available():
                self._cloud = STEdgeAICloud()
                self.backend_name = 'stedgeai_cloud'
                print('Using ST Edge AI Developer Cloud')
            else:
                self.backend_name = 'tflite_python'
                print('Using pure Python TFLite analysis (estimated metrics only)')
                print('For accurate metrics, install stedgeai CLI or set cloud credentials.')
        elif backend == 'stedgeai':
            self._cli = STEdgeAICLI(stedgeai_path)
            self.backend_name = 'stedgeai_cli'
        elif backend == 'cloud':
            self._cloud = STEdgeAICloud()
            self.backend_name = 'stedgeai_cloud'
        else:
            self.backend_name = 'tflite_python'

    def analyze_model(self, tflite_path: str) -> ModelMetrics:
        """Analyze a single TFLite model using the selected backend."""
        if self._cli:
            return self._cli.analyze(tflite_path, target=self.target)
        elif self._cloud:
            if self.cloud_mode == 'analyze':
                return self._cloud.analyze(tflite_path, target=self.target)
            else:
                board = self.TARGET_SPECS.get(self.target, {}).get(
                    'board', 'NUCLEO-H743ZI2'
                )
                return self._cloud.benchmark(
                    tflite_path, board=board, target=self.target
                )
        else:
            return TFLiteAnalyzer.analyze(tflite_path)

    def benchmark_experiment(self, experiment_dir: str) -> ExperimentBenchmark:
        """
        Benchmark all .tflite models in an experiment output directory.

        Args:
            experiment_dir: Path to experiment output (e.g. outputs/uci-har_...)

        Returns:
            ExperimentBenchmark with metrics for all model variants
        """
        exp_dir = Path(experiment_dir)
        tflite_dir = exp_dir / 'tflite'

        exp_name = exp_dir.name
        result = ExperimentBenchmark(
            experiment_name=exp_name,
            experiment_dir=str(exp_dir),
        )

        # Parse experiment name for metadata
        parts = exp_name.split('_')
        if len(parts) >= 4:
            result.dataset = parts[0]
            result.config = parts[1]
            result.exit_type = 'multi' if 'multi' in exp_name else 'single'

        if not tflite_dir.exists():
            print(f'  No tflite/ directory in {exp_dir}')
            return result

        # Find all .tflite files
        tflite_files = sorted(tflite_dir.glob('*.tflite'))
        if not tflite_files:
            print(f'  No .tflite files in {tflite_dir}')
            return result

        print(f'\nBenchmarking {exp_name} ({len(tflite_files)} models)')
        print('-' * 60)

        for tf_path in tflite_files:
            print(f'  Analyzing {tf_path.name}...')
            metrics = self.analyze_model(str(tf_path))
            result.models[tf_path.stem] = metrics

            if metrics.error:
                print(f'    ERROR: {metrics.error}')
            else:
                print(f'    Flash: {metrics.flash_bytes/1024:.1f} KB, '
                      f'RAM: {metrics.ram_bytes/1024:.1f} KB, '
                      f'MACC: {metrics.macc:,}')
                if metrics.inference_time_ms > 0:
                    print(f'    Inference: {metrics.inference_time_ms:.2f} ms')

        # Save per-experiment benchmark report
        if result.models:
            report_path = exp_dir / f'benchmark_report_{self.backend_name}_{self.target}.json'
            target_specs = self.TARGET_SPECS.get(self.target, {})
            report_data = {
                'target': target_specs,
                'backend': self.backend_name,
                'models': [
                    {
                        'experiment': exp_name,
                        'dataset': result.dataset,
                        'config': result.config,
                        'exit_type': result.exit_type,
                        **asdict(m)
                    }
                    for m in result.models.values()
                ]
            }
            with open(report_path, 'w') as f:
                json.dump(report_data, f, indent=2, default=str)
            print(f'  Report saved to {report_path}')

        return result

    def benchmark_all(
        self,
        outputs_dir: str = 'outputs',
        filter_dataset: str = None,
        filter_config: str = None,
    ) -> List[ExperimentBenchmark]:
        """
        Benchmark all experiments in the outputs directory.

        Args:
            outputs_dir: Root outputs directory
            filter_dataset: Only benchmark this dataset (e.g. 'uci-har')
            filter_config: Only benchmark this config (e.g. 'default')

        Returns:
            List of ExperimentBenchmark results
        """
        out_path = Path(outputs_dir)
        if not out_path.exists():
            print(f'Outputs directory not found: {outputs_dir}')
            return []

        experiments = sorted(out_path.iterdir())
        results = []

        for exp_dir in experiments:
            if not exp_dir.is_dir():
                continue

            # Apply filters
            name = exp_dir.name
            if filter_dataset and not name.startswith(filter_dataset):
                continue
            if filter_config and f'_{filter_config}_' not in name:
                continue

            # Check for tflite directory
            if not (exp_dir / 'tflite').exists():
                continue

            result = self.benchmark_experiment(str(exp_dir))
            results.append(result)

        return results

    @staticmethod
    def generate_report(
        benchmarks: List[ExperimentBenchmark],
        output_path: str = None,
        target: str = 'stm32h7'
    ) -> str:
        """
        Generate a deployment benchmark report.

        Args:
            benchmarks: List of experiment benchmarks
            output_path: Path to save JSON report
            target: Target MCU for fit/no-fit analysis

        Returns:
            Formatted summary string
        """
        target_specs = BenchmarkRunner.TARGET_SPECS.get(target, {})

        lines = []
        lines.append('=' * 90)
        lines.append('DEPLOYMENT BENCHMARK REPORT')
        lines.append(f'Target: {target_specs.get("name", target)} '
                      f'({target_specs.get("core", "")}, '
                      f'{target_specs.get("freq_mhz", "")} MHz)')
        lines.append(f'Flash: {target_specs.get("flash_kb", "?")} KB, '
                      f'RAM: {target_specs.get("ram_kb", "?")} KB')
        lines.append('=' * 90)

        all_results = []

        for bench in benchmarks:
            lines.append(f'\n--- {bench.experiment_name} ---')

            header = (f'{"Model":<30} {"Quant":<14} {"Flash KB":>10} '
                      f'{"RAM KB":>10} {"MACC":>12} {"Fit?":>5}')
            lines.append(header)
            lines.append('-' * 85)

            for name, m in bench.models.items():
                flash_kb = m.flash_bytes / 1024
                ram_kb = m.ram_bytes / 1024

                # Check if model fits
                fits_flash = flash_kb <= target_specs.get('flash_kb', float('inf'))
                fits_ram = ram_kb <= target_specs.get('ram_kb', float('inf'))
                fits = 'YES' if (fits_flash and fits_ram) else 'NO'

                macc_str = f'{m.macc:,}' if m.macc > 0 else 'est.'

                line = (f'{name:<30} {m.quant_type:<14} {flash_kb:>9.1f} '
                        f'{ram_kb:>9.1f} {macc_str:>12} {fits:>5}')

                if m.inference_time_ms > 0:
                    line += f'  {m.inference_time_ms:.2f}ms'

                if m.deployment_note:
                    line += ' *'

                lines.append(line)

                all_results.append({
                    'experiment': bench.experiment_name,
                    'dataset': bench.dataset,
                    'config': bench.config,
                    'exit_type': bench.exit_type,
                    **asdict(m)
                })

        # Notes
        has_dynamic = any(
            m.quant_type == 'dynamic_range'
            for b in benchmarks for m in b.models.values()
        )
        if has_dynamic:
            lines.append('\n* Dynamic range models: deployed as float32 on STM32 '
                          '(stedgeai does not support dynamic quantization for MCU inference)')

        report = '\n'.join(lines)

        # Save JSON
        if output_path:
            with open(output_path, 'w') as f:
                json.dump({
                    'target': target_specs,
                    'backend': benchmarks[0].models[
                        next(iter(benchmarks[0].models))
                    ].backend if benchmarks and benchmarks[0].models else 'none',
                    'models': all_results
                }, f, indent=2, default=str)
            print(f'\nReport saved to {output_path}')

        return report


# ============================================================
# CLI entry point
# ============================================================

def main():
    """CLI entry point for deployment benchmarking."""
    import argparse

    parser = argparse.ArgumentParser(
        description='Benchmark EfficientHAR-Lite TFLite models for MCU deployment'
    )
    parser.add_argument(
        '--outputs-dir', type=str, default='outputs',
        help='Root outputs directory (default: outputs)'
    )
    parser.add_argument(
        '--experiment', type=str, default=None,
        help='Benchmark a single experiment directory'
    )
    parser.add_argument(
        '--model', type=str, default=None,
        help='Benchmark a single .tflite file'
    )
    parser.add_argument(
        '--backend', type=str, default='auto',
        choices=['auto', 'stedgeai', 'cloud', 'python'],
        help='Backend: auto, stedgeai (CLI), cloud (Developer Cloud), python (estimates)'
    )
    parser.add_argument(
        '--target', type=str, default='stm32h7',
        choices=['stm32h7', 'stm32g4', 'stm32f401', 'stm32l4'],
        help='Target STM32 series (default: stm32h7)'
    )
    parser.add_argument(
        '--stedgeai-path', type=str, default=None,
        help='Path to stedgeai binary'
    )
    parser.add_argument(
        '--dataset', type=str, default=None,
        help='Filter by dataset (e.g. uci-har, mhealth, pamap2)'
    )
    parser.add_argument(
        '--config', type=str, default=None,
        help='Filter by model config (e.g. tiny, default, large)'
    )
    parser.add_argument(
        '--report', type=str, default=None,
        help='Path to save JSON report (default: outputs/benchmark_report.json)'
    )
    parser.add_argument(
        '--cloud-mode', type=str, default='benchmark',
        choices=['benchmark', 'analyze'],
        help='Cloud mode: benchmark (real board timing) or analyze (estimates only)'
    )

    args = parser.parse_args()

    # Initialize runner
    runner = BenchmarkRunner(
        backend=args.backend,
        target=args.target,
        stedgeai_path=args.stedgeai_path,
        cloud_mode=args.cloud_mode,
    )

    # Run benchmarks
    if args.model:
        # Single model
        metrics = runner.analyze_model(args.model)
        print(f'\n{metrics.model_name}:')
        print(f'  Quant type:   {metrics.quant_type}')
        print(f'  File size:    {metrics.file_size_kb:.1f} KB')
        print(f'  Flash:        {metrics.flash_bytes/1024:.1f} KB')
        print(f'  RAM:          {metrics.ram_bytes/1024:.1f} KB')
        print(f'  MACC:         {metrics.macc:,}')
        if metrics.inference_time_ms > 0:
            print(f'  Inference:    {metrics.inference_time_ms:.2f} ms')
        if metrics.deployment_note:
            print(f'  Note:         {metrics.deployment_note}')
        if metrics.error:
            print(f'  Error:        {metrics.error}')

    elif args.experiment:
        # Single experiment
        result = runner.benchmark_experiment(args.experiment)
        report = BenchmarkRunner.generate_report(
            [result],
            output_path=args.report,
            target=args.target
        )
        print(report)

    else:
        # All experiments
        benchmarks = runner.benchmark_all(
            outputs_dir=args.outputs_dir,
            filter_dataset=args.dataset,
            filter_config=args.config,
        )

        if benchmarks:
            report_path = args.report or os.path.join(
                args.outputs_dir, 'benchmark_report.json'
            )
            report = BenchmarkRunner.generate_report(
                benchmarks,
                output_path=report_path,
                target=args.target
            )
            print(report)
        else:
            print('No experiments with TFLite models found.')
            print('Run training with --quantize first, or specify --experiment.')


if __name__ == '__main__':
    main()
