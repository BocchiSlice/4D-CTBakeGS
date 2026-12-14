# 4D-CTBakeGS

![4D CTBakeGS demo](readme_demo.gif)



https://github.com/user-attachments/assets/eabcfa90-f5ff-4f95-858e-891501029eba


Convert a 4D CT (breathing or heartbeat) into one set of Gaussian splats, without training, and play it in a web browser. You can change the viewpoint, the cut plane and the instant freely.

## Use

1. Open `CTBakeGS_4D.html` in a current browser (Chrome recommended). Nothing to install, and the CT data stay on your computer.
2. Load a 4D CT, either as a DICOM series or as a `.ct4d` file.
3. Choose a transfer function and convert. Ten phases take about 3–4 minutes.
4. Export the result as a single HTML viewer to share or open later.

Add `?bench=1` to a viewer's address to measure its frame rate.

## Data

The demo uses the truncal valve 4D CT sample from SlicerHeart (Lasso et al., Front. Cardiovasc. Med. 2022). Converted splat sets are not distributed.

For research and education only; not for diagnosis.

## Citation

Paper: H. Fukuda and T. Hosoya, "4D CTBakeGS: Baking Photorealistic 4D CT into Eulerian Gaussian Splats," arXiv (link to be added).

## License

MIT (see LICENSE).
