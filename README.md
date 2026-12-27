# Protean: Seismic Fault Segmentation with a U-Net and a Graph Network

Protean finds faults in 2D seismic slices and turns them into a graph, so that each part of a fault can be checked by its geometry. It uses data from the Gullfaks field in the North Sea and comes with a Streamlit app.

![Gullfaks seismic slice](notebook/Gullfaks_Preview.png)

## How it works

```mermaid
graph LR
    A["SEG-Y volume and<br/>fault sticks"] --> B["Image and mask pairs"]
    B --> C["U-Net<br/>fault probability"]
    C --> D["Skeleton<br/>1 pixel wide"]
    D --> E["KDTree graph<br/>pixels as nodes"]
    E --> F["Graph attention network<br/>node flags"]
```

1. **Data:** fault sticks (X, Y, time) are matched to seismic traces to make image and mask pairs. The recording delay in the SEG-Y header is used to line up the time axis.
2. **Segmentation:** a U-Net with batch normalisation predicts a fault probability for each pixel at 128x128.
3. **Graph:** the predicted mask is thinned to a skeleton. Nearby pixels are joined with a KDTree search.
4. **Node flags:** a two-layer graph attention network (GAT) flags nodes that are both deep and steep.

## Problems solved

| Problem | Fix |
|---|---|
| Thin faults vanished when slices were resized to 128x128 | 3x3 dilation of the masks |
| Very few fault pixels compared with background | Weighted BCE loss (fault weight 10) |
| Fault labels did not line up with the seismic image | Read the recording delay from the SEG-Y header |
| Empty masks crashed the graph step | The pipeline skips the graph when no fault is found |

## Status and limits

This is a prototype. Please read these points before using the results.

- **No held-out score yet.** The U-Net was trained on all the slices. Its loss fell to 0.083 after 30 epochs, but this is training loss and does not measure accuracy on new data.
- **Slices overlap.** They come from one volume with a small step, so a fair test needs a split by area, not a random split.
- **The GAT learned a rule, not real risk.** It was trained on one synthetic mask with a vertical and a horizontal line, labelled by a depth and steepness rule. Its flags are not a measured leakage risk.
- **The amplitude input to the GAT is a constant placeholder.**
- **The text report in the app is a fixed template** filled with values from the graph. It must not be used for drilling decisions.

## Run the app

```bash
git clone https://github.com/Lakshya44444/byop_final
cd byop_final
pip install -r requirements.txt
```

The app needs the image slices in `dataset_final/`. They are in the earlier repository:

```bash
git clone https://github.com/Lakshya44444/protean_geo_platform
cp -r protean_geo_platform/notebook/dataset_final .
streamlit run app_f.py
```

The app shows the seismic slice, derived attributes (phase, relative impedance, entropy), the fault map and the fault graph. The Base Cretaceous depth is read from the well tops file.

## Files

| Path | Content |
|---|---|
| `app_f.py` | Streamlit app |
| `model_utils.py` | Model classes and graph building |
| `notebook/01_Data_Engineering.ipynb` | SEG-Y and fault sticks to image pairs |
| `notebook/02_Model_Training.ipynb` | U-Net and GAT training |
| `notebook/FINAL.IPYNB` | Final 30-epoch training and full pipeline |
| `*.pth` | Saved weights |
| `Well Tops/` | Well tops exported from Petrel |

## Next steps

- Split the volume by area and report Dice, IoU and recall on unseen slices
- Compare with a simple baseline such as a coherence attribute
- Replace the synthetic graph labels with interpreted faults

## Author

Lakshya Gupta, Geological Technology, IIT Roorkee
