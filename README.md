<h1 align="center"><img src="assets/images/prism.png" alt="" width="48" height="48" align="absmiddle"> PRISM</h1>

<p align="center">
  <strong>Prompt-Queried Rotation-Equivariant Representations<br>for Outdoor Point Cloud Registration under Large Rotations</strong>
</p>

<p align="center"><em>Accepted at AAAI 2027</em></p>

<p align="center">
  <a href="https://scholar.google.com/citations?user=iI1UIl8AAAAJ">Guohao Peng</a><sup>1∗</sup> ·
  <a href="https://scholar.google.com/citations?user=bB8c5TMAAAAJ">Yichen Zhou</a><sup>1∗†</sup> ·
  <a href="https://scholar.google.com/citations?user=p-xZwusAAAAJ">Heshan Li</a><sup>1</sup> ·
  <a href="https://github.com/GPPPPP">Zhipeng Gu</a><sup>1</sup> ·
  <a href="https://scholar.google.com/citations?user=AMqRaH4AAAAJ">Yanpu Yun</a><sup>1</sup><br>
  <a href="https://wangyuanzhe90.github.io/">Yuanzhe Wang</a><sup>2</sup> ·
  <a href="https://yfyue-bit.github.io/">Yufeng Yue</a><sup>3</sup> ·
  <a href="https://scholar.google.com/citations?user=NZNN3WIAAAAJ&amp;hl=en">Danwei Wang</a><sup>1</sup>
</p>

<p align="center">
  <sup>1</sup> Nanyang Technological University · <sup>2</sup> Shandong University · <sup>3</sup> Beijing Institute of Technology<br>
  <sup>∗</sup> Equal contribution · <sup>†</sup> <a href="mailto:yichen003@e.ntu.edu.sg">Corresponding author</a>
</p>

<p align="center">
  <a href="https://ea510chan.github.io/PRISM/"><img src="https://img.shields.io/badge/Project_Page-5155A6?style=for-the-badge&amp;logo=github&amp;logoColor=white" alt="Project Page"></a>
  <img src="https://img.shields.io/badge/arXiv-Coming_soon-596579?style=for-the-badge&amp;logo=arxiv&amp;logoColor=white" alt="arXiv (coming soon)">
  <img src="https://img.shields.io/badge/Paper-Coming_soon-596579?style=for-the-badge" alt="Paper (coming soon)">
</p>

> **TL;DR** PRISM enables robust outdoor point cloud registration under large rotations: it uses learnable prompts to capture salient patch geometry, generates multi-scale pose hypotheses, and reconstructs super-resolution correspondences for precise alignment.

## Method

![PRISM pipeline from source and reference scans to the refined pose](assets/images/method.png)

PRISM estimates the rigid transform that maps the source scan into the reference frame in three steps.

1. **Prompt-Queried Aggregation (PQA)** uses learnable prompts to capture informative geometry within each patch.
2. **Multi-Scale Hypothesis Proposer (MHP)** generates candidate poses at the global, patch, and point levels.
3. **Super-Resolution Refinement (SRR)** recovers sub-voxel correspondences to refine the final pose.

## News

- **2026-12-02** — Our paper was accepted at **AAAI 2027**.
