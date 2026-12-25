# Attribution and licensing

AdaptiveHAR Part 3 is the course project's inference and evaluation contribution. This package does not assign a new open-source license to teammates' original work or redistribute external training datasets/checkpoints. Preserve the team's attribution when integrating it into the shared course submission.

EfficientHAR-Lite: oezeb / Ezekiel B. Ouedraogo, <https://github.com/oezeb/efficienthar-lite>, pinned revision `7f1e0738b7f143608634b9b612196d7aab4d282a`. The bundled `upstream/efficienthar-lite/src/` snapshot is unchanged; its **MIT license and copyright notice** are reproduced at `upstream/efficienthar-lite/LICENSE`. The Keras 3 compatibility bridge executes the selected upstream model function with backend bindings in the software acceptance tests; it does not modify the vendored file. Formal inference loads Part 2 supplied checkpoints.

PAMAP2 Physical Activity Monitoring: A. Reiss, UCI Machine Learning Repository, 2012, DOI <https://doi.org/10.24432/C5NW2H>, CC BY 4.0. Part 1 preprocessing/corruption files and Part 2 model handoff are external team deliverables; they must be obtained and attributed separately. No sensor training/test tensor files or neural-network weight files are included in this ZIP. Prediction/route and measured timing artifacts are included as project results.

Python libraries are external dependencies described by the preserved lock files. Their distributions and associated licenses are obtained when installing those dependencies; wheels and virtual environments are not bundled.
