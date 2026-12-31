# Detector training and model licensing notes

The annotation store, capture archive, label format and YOLO dataset exporter are separate from the optional training framework. They do not require Ultralytics.

The optional scripts in this folder use Ultralytics YOLO when explicitly invoked. Ultralytics currently states that its code, architectures, training pipelines and trained/fine-tuned weights are offered under AGPL-3.0 by default, and that a commercial Enterprise License is needed for specified uses that do not meet the AGPL open-source route.

Before installing `requirements-training.txt`, using pretrained weights, training custom weights, or distributing/deploying a model, review the current official terms:

- https://www.ultralytics.com/license
- https://docs.ultralytics.com/

This repository's open availability alone should not be treated as a legal determination that the entire Daisy/MatrixFlow system satisfies every applicable AGPL condition. The project may have components with separate licences and external dependencies. Obtain appropriate legal/licensing review before a production, proprietary, commercial, embedded, hosted or internal business deployment.

The model loader in `experiments/embodied_intelligence/fabric/vision_model.py` deliberately accepts a local checkpoint path. It does not force the project to use Ultralytics. A compatible detector adapter from another framework can be added behind the same vision-worker interface.

No model is downloaded, trained, fine-tuned or deployed by the annotation or capture utilities. Training starts only when the operator explicitly runs `train_dayz_detector.bat` or the Python training script.
