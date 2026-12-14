# Adversarial Attacks and Robustness in Autonomous Driving Systems

## A Paired Test of a Traffic-Sign Classifier



## Project overview

This project examines how small image changes affect a convolutional neural network (CNN) trained to classify traffic signs. The experiment compares uniform brightening with the Fast Gradient Sign Method (FGSM). Brightening increases every color value by the same amount. FGSM uses the model's loss gradient to choose which values to increase or decrease.

Both methods are applied to the same test images using the same trained model and maximum change per color channel. The evaluation records overall accuracy and how often a previously correct prediction becomes wrong.

## Repository contents

| Folder | Contents |
|---|---|
| `Paper/` | Final seminar paper in PDF format. |
| `notebooks/` | Training, evaluation and example-figure notebooks. |
| `results/` | Saved model, predictions, summary metrics, training settings and result graphs. |
| `latex/` | IEEE conference source, figure files and annotated BibTeX references. |
| `Milestones/` | Earlier drafts and project milestones. |

## Dataset and model

The project uses the German Traffic Sign Recognition Benchmark (GTSRB), downloaded through Torchvision. The training archive used in this experiment contains 26,640 images. The official test set contains 12,630 images. Both sets cover 43 sign classes.

Each RGB image is resized to 32 × 32 pixels and scaled to the range 0–1. The CNN contains two convolutional layers with 32 and 64 output channels. Each layer is followed by ReLU and max pooling. A fully connected layer with 128 units feeds an output layer with 43 class scores.

The network is trained from scratch for five epochs using cross-entropy loss and Adam, with a learning rate of 0.001, a batch size of up to 128 and a random seed of 42. The full training split is used without a separate validation set. The fifth checkpoint is fixed in advance and used for testing.

Dataset information is available from the
[German Traffic Sign Benchmarks project](https://github.com/houbensebastian/GermanTrafficSignBenchmarks#gtsrb--german-traffic-sign-recognition-benchmark).

The notebooks download the required GTSRB images and labels
automatically through Torchvision.

## Evaluation and main results

The trained weights stay fixed during evaluation. Both changes use levels of 0, 1, 2, 4 and 8 divided by 255. Each level starts from the original resized image. Values are clipped to the range 0–1.

The paper reports the original run with 81.89% clean test accuracy and a final mean training loss of 0.0963.

| Image condition | Test accuracy | Induced error rate |
|---|---:|---:|
| Original | 81.89% | 0.00% |
| Brightened at 4/255 | 81.67% | 0.94% |
| FGSM at 4/255 | 32.75% | 60.01% |
| Brightened at 8/255 | 81.37% | 1.97% |
| FGSM at 8/255 | 17.01% | 79.23% |

Test accuracy uses all 12,630 images. The induced error rate uses the 10,343 images that the model originally classified correctly.

At 4/255, brightening caused 97 new errors and FGSM caused 6,207. All 97 brightening errors also occurred under FGSM. Another 6,110 images remained correct after brightening but became wrong under FGSM.

## Notebooks

### 01_Train_and_Evaluate.ipynb

This notebook downloads and prepares the dataset, trains the CNN, evaluates both image changes, plots the induced error rates and saves the results as a ZIP file.

### 02_Create_Example_Figure.ipynb

This notebook loads the saved model and predictions from the original results ZIP. It selects the first test image that remained correct after brightening but became wrong under FGSM at 4/255. It recreates the changes and checks the predictions against the saved record before generating `sign-example.pdf`.

For the selected 30 km/h sign, the model predicts 30 km/h on the original and brightened images, and 20 km/h after FGSM.

## Running the project

1. Open a notebook in Google Colab and run its cells in order. The project uses Python, PyTorch, Torchvision, Pillow, pandas and Matplotlib.
2. Use the first notebook to train and evaluate a fresh model. Download its results ZIP before closing Colab.
3. Use the second notebook with the original results ZIP to recreate the example used in the paper.
4. Open the source in `latex/` in Overleaf and compile it with pdfLaTeX and BibTeX. Keep the required figure files beside the main source.

The original recorded run used a CPU, Python 3.13.18, PyTorch 2.14.1+cpu, Torchvision 0.29.1+cpu and Pillow 11.3.0. A fresh run may produce different results. Use the original saved archive when checking the paper's measurements.

## Saved results

| File | Description |
|---|---|
| `classifier.pt` | Trained CNN weights. |
| `run.json` | Training settings, software versions and training losses. |
| `predictions.csv` | True labels, original predictions and predictions under each change. |
| `metrics.csv` | Accuracy, losses of correct predictions and corrections for each condition. |
| `paired_errors.pdf` | Induced error graph in PDF format. |
| `paired_errors.png` | The same graph in PNG format. |

## Scope 

The experiment evaluates one CNN trained with one random seed on cropped traffic-sign images. It measures the effect of digital image changes. Assessing their effect on a vehicle would require further testing across camera frames and vehicle actions.


## Relevance of the references

- **Eykholt et al. (2018)** demonstrate physical attacks on
  traffic-sign classifiers. Their study provides the physical
  stop-sign example discussed in this paper.

- **Goodfellow et al. (2015)** introduce FGSM, the adversarial
  attack implemented in this project.

- **Sato et al. (2021)** examine attacks on automated lane
  centering. Their work helps explain how perception errors
  can affect vehicle behavior.

- **Stallkamp et al. (2012)** describe GTSRB, the traffic-sign
  benchmark used to train and test the CNN.

- **Torchvision contributors** provide the GTSRB loader used
  to download and read the dataset.

- **Kingma and Ba (2015)** introduce Adam, the optimizer used
  to update the CNN weights during training.

- **Madry et al. (2018)** explain robustness through the
  worst-case loss within a bounded set of input changes.
  Their work informs the discussion of the experiment's limits.

- **Athalye et al. (2018)** show how unreliable gradients can
  make defenses appear effective. Their findings support
  caution when interpreting unsuccessful gradient-based attacks.

These relevance notes are also included in the `annote` fields
of the BibTeX entries in the `latex` folder.