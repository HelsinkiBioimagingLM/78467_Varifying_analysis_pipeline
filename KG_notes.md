# Code Review Notes

## Novelty of pipeline

I quickly scanned the papers that cite the tools listed in the "What's Already Published" section of the provided document:

1. The mito-QC reporter itself and the basic red-only-puncta logic was published by the McWilliams/Ganley group, describing the mCherry-GFP tandem tag and quantification via increase in red-only mCherry signal when GFP is quenched in lysosomes.
<https://www.ncbi.nlm.nih.gov/pmc/articles/PMC6961211/>
2. The mito-QC Counter — a semi-automated FIJI macro — is the standard published tool for this reporter. It works by taking an intensity profile along a line and calling mitolysosomes as peaks of red intensity above a threshold (mean + stdDev) — i.e., a single global intensity threshold on line profiles, not a per-object ratio classifier, and not designed for whole-tissue watershed segmentation with zonation.
<https://www.researchgate.net/figure/The-mito-QC-Counter-a-macroinstruction-for-FIJI-to-assess-mitophagy-with-the-mito-QC_fig1_338018163>
3. More broadly in the field, there's MitoLandscape a semi-automated pipeline combining Airyscan imaging, ImageJ/3DSlicer segmentation, ilastik pixel classification, and custom Python for single-cell mitochondrial morphology in tissue — different reporter system (not mito-QC), focused on morphology not mitophagy flux.
<https://www.ncbi.nlm.nih.gov/pmc/articles/PMC12635438/>
4. There's also a Rosella-based automated high-content platform using automated imaging and analysis pipelines to stage autophagy/mitophagy intermediates at high throughput, but that's a different fluorescent sensor (Rosella, not mito-QC) and cell culture, not tissue.
<https://pmc.ncbi.nlm.nih.gov/articles/PMC6603000/>

From what I saw in the articles that cite the above papers, and from doing some literature searching, there are not any pipelines that do *exactly* what is being created here, but there are many sub cellular object-based analysis pipelines that already exist. This pipeline is also likely to be highly specific to analyzing the type of data you collected, so I would present the pipeline as an approach that could adapted for other microscopy modalities or samples rather than as a novel all-in-one tool that can be easily used on other images of Mito-QC expression in the liver.

### Things to check

- [ ] Rigidity of `analyze_input_files` function and overall file checking. Does it error out the pipeline if any warnings are triggered? Seems far too rigid for practical use
- [x] Does chunking approach cover all files? - **May not work as assumed, should check more carefully**
- [x] What is Channel 4? Is it important?
  - Answer: An extra marker that is used for different scopes of analyses than this project
- [x] Are the segmentation results for the gfp signal the goal result? Seems too fragmented to be useful - **Identifying if mCh puncta are GFP(+) seems most important**

### Alternatives for less computation and possibly more consistent results

Nuclei may be more reliably segmented with CellPose4, fewer false detections with fewer steps but would require a new environment to run.

### Things tested for GFP

- Global thresholds on top hat + median filtered images - not a good fit for the variable expression
- Histogram equalizing - not a good fit for this data
- Local thresholding on top hat only - too much background included
- **Local thresholding on top hat + median/gaussian filter - better fit, still need to reduce the background included**

### Things tested for mCh

- Top hat with a gaussian filter and ostu threshold seems like a good option

### Things tested for Cell Segmentation

- Large median filter (disk with r=35)