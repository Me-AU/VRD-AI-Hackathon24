# VisionRD AI Hackathon 2024 · Training on video clips of different lengths

<a name="visionrd-ai-hackathon-2024-"></a>

## My contribution · Testing short clips in a training batch

Our VisionRD team worked on temporal action segmentation, assigning an action to every video frame. I co-designed the training workflow and wrote a [notebook and training loop](https://github.com/Me-AU/VRD-AI-Hackathon24/blob/88a77f56739620126702271581703231bf4b83bb/dataloader/test.ipynb) that connected [our loader](https://github.com/Me-AU/VRD-AI-Hackathon24/blob/88a77f56739620126702271581703231bf4b83bb/dataloader/action_dataloader.py) to a small temporal convolution network. [Notebook commit](https://github.com/Me-AU/VRD-AI-Hackathon24/commit/88a77f56739620126702271581703231bf4b83bb)

A batch containing clips of three and two frames has six positions for five real frames. If the training loop treats the last position as class zero, it learns an extra example of an action that never occurred. I checked how padding reaches the loss function.

[![Clip A has three labeled frames. Clip B has two, with its third position masked out and its target set to minus 100.](https://raw.githubusercontent.com/Me-AU/engineering-case-studies/main/assets/action-segmentation-batch.png)](https://github.com/Me-AU/engineering-case-studies/blob/main/cases/action-segmentation-batching.md)

For the unwarped example, clip B has targets `[0, 1, -100]` and mask `[1, 1, 0]` for each class. The zero in the mask marks padding. The loss ignores target `-100` so the padded frame cannot count as an action.

### Reproduce the boundary check

Run the [standalone CPU check](check_action_batch.py) from the repository root. It generates features and labels in a temporary directory. The tested environment used Python 3.12, CPU PyTorch 2.2.2, NumPy 1.26.4 and SciPy 1.15.2. No video, dataset or model download is needed for the check.

```sh
python check_action_batch.py
```

- **Equal and unequal lengths.** The script runs the loader with and without time warping. It checks the feature shape `(2, 2048, 3)`, target shape `(2, 3)`, mask shape `(2, 2, 3)`, valid classes and padding. Time warping can change which labels appear in valid positions.
- **Training step.** A separate one-layer CPU example takes a gradient step on the unwarped batch. I also reran the original notebook for one epoch using generated features, temporary paths and CPU execution. Both runs produced finite loss and changed weights.
- **Failure case.** Give the loader three feature frames but only two labels for the longer clip. With both target sequences now two positions long, the loader allocates too little space and raises a size error. The check passes when it reproduces this failure.

These checks cover input preparation and the training interface. They provide no measure of segmentation accuracy on real videos. [Read the illustrated batching case](https://github.com/Me-AU/engineering-case-studies/blob/main/cases/action-segmentation-batching.md).

## Original hackathon materials

The [VisionRD team](https://github.com/visionrd-ai/AI-Hackathon24) provided the underlying project, including the loader and backbone implementations.

![VisionRD AI Hackathon banner](assets/Banner.png)

The original repository includes data loaders, backbone architectures and visualization tools. The paths below reflect this fork. The CPU example above works without the full hackathon setup.

## 🏗️ Repository Structure

- [Backbone modules](arch/backbone) implement the network architectures.
- [Data loaders](dataloader) prepare frame sequences and detection examples.
- [Utilities](utils) support visualization and annotation conversion.
- [Requirements](requirements.txt) list the original project dependencies.

### Dataset: GTEA (Georgia Tech Egocentric Activity)

#### Key Details:

The original project uses footage of activities such as making tea or preparing a sandwich. For the real data, consult the [GTEA dataset site](https://sites.google.com/view/gtea/) and follow the provider’s access and usage terms.

![Example from the hackathon dataset guide](assets/dataset.jpg)

## 📜 Backbones and Architectures

### Available Architectures

#### ResNet

[Residual networks](arch/backbone/resnet.py) use skip connections between layers.

#### RegNet

[RegNet](arch/backbone/regnet.py) varies the depth and width of network stages.

#### DLA (Deep Layer Aggregation)

[DLA](arch/backbone/dla.py) combines features across layers.

#### Folder Structure

The [backbone guide](arch/backbone/README.md) describes the available modules. The [shared code](arch/backbone/common.py) is in the same directory.

## 🔧 Utility Scripts

### File Structure

The [utility guide](utils/README.md) covers scripts for data inspection, model visualization and label conversion. Examples include [action visualization](utils/action_visualization.py), [label visualization](utils/label_visualization.py) and [XML to COCO conversion](utils/xml2coco.py).

## 🚀 Quick Start

### 1. Clone the Repository

```sh
git clone https://github.com/Me-AU/VRD-AI-Hackathon24.git
cd VRD-AI-Hackathon24
```

### 2. Install dependencies

For the synthetic fixture, use the CPU packages listed in [the boundary check](#reproduce-the-boundary-check). To explore the original hackathon tools, review the pinned requirements in a separate environment.

```sh
python -m pip install -r requirements.txt
```

### 3. Prepare the Dataset

For your own experiments, supply paired feature and label files with matching sequence lengths. Set the mapping, feature and label paths in the [notebook](dataloader/test.ipynb) to match your local directories. The synthetic check generates its own inputs.
