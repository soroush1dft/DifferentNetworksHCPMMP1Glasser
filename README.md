# DifferentNetworksHCPMMP1Glasser

Early experiments on rebuilding the images a person saw from their fMRI data (Natural Scenes Dataset), using voxels from different groups of brain regions. The groups are built from the parcels of the HCP-MMP1 (Glasser) atlas, and the method is taken from [Brain-Diffuser](https://github.com/ozcelikfu/brain-diffuser).

> **Status: early experiments, no longer maintained.** The files were saved as they were during the work. A newer version is being developed privately. Please do not use or cite the output that is still saved in the notebooks.

## Idea

Brain-Diffuser predicts image features from fMRI responses with ridge regression and then lets generative models draw the image. It uses one mask of visual cortex (`nsdgeneral`).

These notebooks run the same steps with other groups of voxels and compare the generated images. The file and folder names in the code use three groups: `nsdgeneral`, `Default` and `Auditory`. The regression can also get extra inputs: the powers of each voxel value up to a chosen degree (1 to 4).

## What is inside

All files are in `scripts/`. Most are Jupyter notebooks, a few steps also exist as plain Python files.

### VDVAE part (file numbers with three digits)

| File | What it does |
|---|---|
| `001_prep_data.ipynb` | Reads the NSD experiment design, splits the images into training and test images, loads the HCP-MMP1 atlas and the `nsdgeneral` mask, and builds a voxel mask from a list of parcel numbers. The saved version uses a list of prefrontal parcels and stops before the fMRI data are loaded. |
| `002_vdvae_extract_features.ipynb` | Runs the pretrained VDVAE on the training and test images and saves the latent variables of its first 31 layers. |
| `003_vdvae_regression.ipynb` | Ridge regression from fMRI to the VDVAE latent variables, for regression degrees 1 to 4. |
| `004_vdvae_reconstruct_images.ipynb` | Gives the predicted latent variables to the VDVAE decoder and saves the generated images. |
| `009_generate_original_images.ipynb` | Decodes the VDVAE latent variables of the test images themselves (from step 002), with no fMRI data involved. These images are the reference in the SSIM comparison of step 008. |
| `005_assessors_score_VDVAE_generated.ipynb`, `005_assessors_score_VDVAE_final_agree.py` | Score the original and the generated images with EmoNet, for the three voxel groups and degrees 1 to 4. |
| `006_assessors_score_save.py`, `006_assessor_scores_marco_idea.py` | The same EmoNet scoring, saved as one JSON file per image folder (degrees 1 and 2). The two files are almost identical. |
| `007_assessors_plot.ipynb` | Scatter plots of the EmoNet scores of original and generated images, with the Pearson correlation. |
| `008_generated_image_assessment.ipynb` | Structural similarity (SSIM) between the generated images and the original images, and between the generated images and the VDVAE reference images. |
| `008_plot.ipynb` | Plots of the SSIM values. |
| `010_assessors_score_VDVAE_generated_memnet.ipynb`, `010_assessors_score_VDVAE_memnet.py` | Score the original and the generated images with MemNet (memorability). |
| `011_assessors_plot_memnet.ipynb` | Empty. |

### CLIP and Versatile Diffusion part (file numbers with two digits)

Notebook versions of the Brain-Diffuser scripts with the same names.

| File | What it does |
|---|---|
| `01_cliptext_extract_features_nsdgeneral.ipynb` | CLIP text features of the image captions. |
| `02_cliptext_regression_nsdgeneral.ipynb` | Ridge regression from fMRI to the CLIP text features. |
| `03_clipvision_extract_features_nsdgeneral.ipynb` | CLIP vision features of the images. |
| `04_clipvision_regression_nsdgeneral.ipynb` | Ridge regression from fMRI to the CLIP vision features. |
| `05_versatilediffusion_reconstruct_images_nsdgeneral.ipynb` | Generates the final images with Versatile Diffusion, starting from the VDVAE image and guided by the predicted CLIP text and vision features. |

## What you need to run it

- **Data:** the [Natural Scenes Dataset](https://naturalscenesdataset.org/), under its terms of use, prepared as in Brain-Diffuser (fMRI responses averaged per image, image arrays, captions). The data are large and are not part of this repository.
- **Models:** the VDVAE code and ImageNet 64 × 64 checkpoint ([VDVAE](https://github.com/openai/vdvae), with the helper files from Brain-Diffuser), the [Versatile Diffusion](https://github.com/SHI-Labs/Versatile-Diffusion) code and checkpoint, and the EmoNet and MemNet assessors from [GANalyze](https://github.com/LoreGoetschalckx/GANalyze).
- **Python libraries:** PyTorch, torchvision, NumPy, SciPy, scikit-learn, scikit-image, pandas, nibabel, nilearn, h5py, Pillow, matplotlib, tqdm, OpenCV. A GPU is needed for the models.
- **Paths:** all folders are written into the files as absolute paths of the machine the code ran on. Change them before running. There is no requirements file.

## Status

These are early experiments, kept public for reference. The notebooks are not cleaned up: some cells were run in a different order, some stop with an error, and the saved output belongs to old runs. Nothing here is maintained. A newer version is being developed privately.

## Licence

MIT, see [LICENSE](LICENSE). The models and the code from other projects that these files use (Brain-Diffuser, VDVAE, Versatile Diffusion, GANalyze) have their own licences.

## References

- Ozcelik, F., & VanRullen, R. (2023). Natural scene reconstruction from fMRI signals using generative latent diffusion. *Scientific Reports*. Code: [Brain-Diffuser](https://github.com/ozcelikfu/brain-diffuser).
- Allen, E. J., et al. (2022). A massive 7T fMRI dataset to bridge cognitive neuroscience and artificial intelligence. *Nature Neuroscience*. (Natural Scenes Dataset)
- Glasser, M. F., et al. (2016). A multi-modal parcellation of human cerebral cortex. *Nature*. (HCP-MMP1 atlas)
