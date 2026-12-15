# Face-X-Ray

An unofficial implementation of Lingzhi Li, Jianmin Bao, Ting Zhang, Hao Yang, Dong Chen, Fang Wen, Baining Guo: Face X-Ray for More General Face Forgery Detection. CVPR 2020.

## Dependancies

install dependancies:

```shell
pip install -r requirements.txt
```

## Usage

### Data Pre-processing

You can extract raw faces, manipulated faces, manipulation mask and face landmarks (saved as `.npy` file) of FaceForensics++ dataset by:

```shell
python extract_faces.py -d ./dataset/FaceForensics++ -o ./dataset/FaceForensics++/extract -c raw
```

Notice the dataset directory should be organized as follows:

<img src="pictures/dir.png" style="zoom: 50%;" />

And the directory "manipulated_sequences" and "original_sequences" are organized as the default structure of FaceForensics++ download script.

#### Some examples of run results

Extracted real faces:

![](pictures/extracted_real_faces.png)

Extracted manipulated faces of Deepfakes:

![](pictures/extracted_manipulated_faces.png)

Extracted manipulation mask of Deepfakes:

![](pictures/extracted_DF_masks.png)

### Train

You can train the model by running:

```shell
python train.py -c ./experiments/default.yaml --hrnet_model ./HRNet/pretrained/hrnetv2_pretrained.pth
```

Experiment configuration can be modified in `./experiments/default.yaml`

The HRNet model is borrowed from [HRNet official repository](https://github.com/HRNet/HRNet-Image-Classification).

The blended image in the paper is generated online during training(`dataset.py`), generation code is borrowed from [the author's repository](https://github.com/AlgoHunt/Face-Xray).

### Evaluate

You can evaluate the trained model by running:

```shell
python evaluate.py --ckpt_dir ./result/xxx -d Deepfakes -c raw -r ./dataset/FaceForensics++ -o ./log
```

### Detect A Video

You can use the trained model to detect a video by running:

```shell
python detect_video.py --ckpt_dir ./result/result_xxxx -v myVideo.mp4 -o ./detect_result
```

The detect script is borrowed from [FaceForensics++ official repository](https://github.com/ondyari/FaceForensics).

#### Execution Result

<img src="pictures/detect_video.gif" style="zoom:50%;" />

### Resources

- HRNet pretrained model

  [BaiduYun(Access Code:npwv)](https://pan.baidu.com/s/18S4J9P0kMBaTKgGJPHByaw).

- My trained Face X-Ray model

  [BaiduYun(Access Code:72qw)](https://pan.baidu.com/s/1Ka3xAfFIyrXa3PdYKTF2Bg) / [Google Drive](https://drive.google.com/file/d/1Vb2sCfeEdQejSSPjlBwNyeXiUMCTOR-H/view?usp=sharing)

- dlib model

  [BaiduYun(Access Code:e0ac)](https://pan.baidu.com/s/13mFjpUbD60o3NefUEb9GSA).

### My result

I only experimented on the FaceForensics++ dataset. Due to limited time, I did not do more exploration on the details of data preprocessing and training process, so the AUC is relatively low compared to the data in the paper.

| Model      | Training Set   | DF Test Set AUC | F2F Test Set AUC | FS Test Set AUC | NT Test Set AUC |
| ---------- | -------------- | --------------- | ---------------- |-----------------|-----------------|
| Face X-ray | Blended Images | 99.252          | 96.276           | 98.666          | 96.408          |


## Training and scoring both detectors

Run the normal Face-X-Ray training command with an additional
`--synthetic-data PATH` pointing to a training folder containing `real/` and
`synthetic/`. Generator-specific subfolders can sit inside `synthetic/`.
EfficientNet-B0 starts from ImageNet weights and fine-tunes for ten epochs
using an 80/20 training/validation split. Its preprocessing resizes RGB images
to 256 by 256 before taking a 224-pixel crop. Keep test images outside this folder.
The run directory contains both the best EfficientNet checkpoint and the Face-X-Ray
checkpoint. Face-X-Ray training uses its usual mask and classification losses.
During backbone training, validation uses the original X-Ray classifier and
EfficientNet. After selecting the best backbone, training freezes it for one
extra pass over the training loader and fits a class-balanced logistic regression
using the v3 L2 setting (0.001). The run saves `swap_head.pt` and reports final
combined metrics on the validation split. This fit uses the configured training
faces and augmentations. To train on actual FaceSwap samples, include
`FaceSwap` in `DATASET.TRAIN_SET.FF_USE` in the experiment YAML.

### Face-swap classifier

The bundled [v3 classifier](https://github.com/Huypham251/Face-X-Ray-Improved/tree/bfcb3c3f6d1d1b051c698f6ad561c6af1b0baf7c)
uses the original trained Face-X-Ray backbone from Resources. Its 543 inputs
are channel means and maxima from all four HRNet branches, plus the X-Ray
mask mean, brightest 1% mean and maximum. The checkpoint stores the feature
normalization and logistic weights. Its feature names were converted to Python
strings for safe loading with PyTorch.

Evaluation and video prediction use the higher of the swap and EfficientNet
fake probabilities at a 0.5 decision boundary. The mask comes from Face-X-Ray.
Video frames are letterboxed to 512 pixels and JPEG-encoded at quality 75
before taking the largest detected face's 2x context and the 256-pixel X-Ray
window. EfficientNet gets the crop from the original frame. FaceForensics++
evaluation uses the dataset's existing aligned windows.

Pass that run directory to `evaluate.py --ckpt_dir` or
`detect_video.py --ckpt_dir` with the usual dataset or video arguments.
For an existing Face-X-Ray checkpoint, `--synthetic-checkpoint PATH` selects a
separately trained EfficientNet-B0 state dictionary.
The swap classifier is selected in this order: explicit `--swap-head PATH`,
`swap_head.pt` in the run directory, then the bundled
`checkpoints/feature_head/swap_classifier/head.pt`. Pair a custom backbone with
the head fitted on its features.
