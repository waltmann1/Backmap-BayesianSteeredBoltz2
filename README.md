<div align="center">
  <div>&nbsp;</div>
  <img src="docs/github_logo_v4.png" width="450"/>
</div>

## Branch `cg-potential`: coarse-grained backmapping (waltmann1 fork)
This branch of the fork adds coarse-grained (CG) backmapping on top of the Bayesian-steered Boltz-2 code below: given CG bead positions, sample all-atom structures whose beads match them. It is the Boltz-2 engine for a future `msback2` (a pure-Python repo, successor to MSBack, which uses Chroma). Work in progress; stock Boltz behaviour is unchanged.

- `src/boltz/colvars/cg_potential.py`: `CGMap`/`CGBead` (a bead is a weighted set of atoms identified by chain, residue position, atom name; a Cα preset is included) and `CGPotential`, a Gaussian likelihood (harmonic when `allowed=0`, width `sigma`, default 1 Å) on bead positions after rigid alignment of the target onto the sample.
- `src/boltz/colvars/cg_sample.py`: `CGSampler` / `cg_sample()`, a pure-Python entry point (no CLI) that runs steered sampling and exposes `sigma`, `allowed`, particle and resampling settings and the diffusion hyperparameters. Its defaults are the settings that worked in our tests: a CG-aligned start at 125 Å (`start_noise`), a per-bead gain (`bead_gain_n_ref=5`) and Boltz's VDW overlap term in the last 10 guided steps (`vdw_late_steps=10`); `None` switches each off, see below.
- `src/boltz/colvars/cg_init.py`: the CG-aligned start (`x_ref`, the cut of the schedule) and the late-VDW step count.
- `src/boltz/colvars/cg_loaders.py`: reads OpenMSCG/mstool map YAMLs and builds a Boltz input from a PDB. File formats are kept out of `CGPotential`.
- `src/boltz/colvars/cg_fixed.py`: `FixedAtoms`, known atoms (e.g. neighbouring chains, a "halo") that are held exactly in place while the other chains are sampled; see below.
- Edits to existing code, all in `diffusionv2.py` and all inactive unless used: `steering_args["potentials"]` is used if given (otherwise `get_potentials`), and `AtomDiffusion` has four optional attributes, all `None` by default (stock behaviour): the hooks `x0_hook` and `alignment_weights`, and `start_sigma` with `init_coords_hook` (a start from a given state at a lower noise level, see below).
- `tests/test_cg_potential.py`, `tests/test_cg_fixed.py` and `tests/test_cg_gain_init.py` (no GPU needed), `cg_tests/mprotein/` (M-protein homodimer example).
- `cluster/`: reproducible install and job scripts for the Beagle3 cluster, see [`cluster/README.md`](cluster/README.md).

Known limits: very tight `sigma` (below about 0.75 Å, harmonic form) can make guidance diverge, with no guard yet. Only protein chains are supported by the loaders so far. Fixed atoms have only been tested with one fixed chain next to one free chain (a homodimer) and a few seeds; several fixed chains, other molecule types and larger numbers of seeds are untested.

### Fixed ("halo") atoms
```python
from boltz.colvars.cg_fixed import FixedAtoms
fixed = FixedAtoms.from_structure("neighbours.pdb", chains=["B"])   # heavy atoms, in the same frame as the CG targets
res = sampler.sample(inputs_dict, "out", cg_map, target, fixed=fixed)  # cg_map/target include chain B's beads
res.fixed_transform[0]   # rigid motion taking the sampled structure's frame onto the known frame (see apply_transform)
```
The fixed atoms end exactly at their known positions (up to that rigid motion) and the other chains are sampled around them. Three things make this work, and they are what `fixed=` switches on:
1. **x0 mask**: every x0 prediction of the fixed atoms is replaced by the known coordinates, superposed on the current noisy fixed atoms (the sampler re-centres and rotates the coordinates every step).
2. **Alignment on the fixed atoms only**: each step the sampler rigidly re-aligns the noisy coordinates onto x0 (`alignment_reverse_diff`, on by default). Fitted on all atoms, any mismatch of the free chain with its own prediction rotates the whole system relative to the fixed atoms, and the free chain ends up mis-posed. In a deterministic replay of a failing seed this took the free chain from 22.65 Å off (153 clashes) to 2.5 Å off (2 clashes). `AtomDiffusion.alignment_weights` limits that fit to the fixed atoms.
3. **A non-forced template** (`fixed_template=True`, default): the fixed atoms are given to the trunk as a template with `force: false`, so the pair representation describes the geometry that is held fixed. This needs `inputs` as a dict. It improved the free chain's accuracy (internal RMSD about 1.3–1.6 Å against 2.2 Å) in the M-protein dimer test.

Requirements: `step_scale=1` (the sampler's default here; otherwise the last step does not land on x0 and a warning is raised), the CG map should contain the fixed chains' beads (otherwise the free chain's placement against them is left to the prior; a warning is raised), and the fixed atoms' coordinates must be in the CG target frame.

### Start state, per-bead gain and late VDW (what the defaults are and why)
Three settings of `CGSampler.sample` make the backmapping stable on the systems we tested (HIV capsid pentamer of 5 x 221 residues with one IP6, 130 or 44 beads per chain, and the M-protein dimer). Each is off with `None`.

1. **`start_noise=125` (CG-aligned start).** Stock Boltz starts from pure noise at sigma = 2560 Å and fixes the arrangement of the chains before the CG guidance switches on (it acts only below about 125 Å). Chains of identical sequence then come out in an arbitrary assignment, and the Gaussian has to drag them ~35 Å to their beads. On the pentamer with IP6 this blew up on 2 of 3 seeds, with a CG-aligned start none of about 40 pentamer runs blew up (the dimer blew up once, at a 20 Å start). The reverse process now starts at `start_noise` from `x_ref + sigma * eps`, where `x_ref` puts each atom of a bead at the bead's target, atoms in no bead on a straight line between the neighbouring beads of their chain, and fixed atoms at their known coordinates (`boltz.colvars.cg_init`). Only the steps with sigma <= `start_noise` run (about 119 of 200 at 125 Å); `sampling_steps` is still the length of the full schedule. Choosing the level:
   - 125 Å is safe for every map we tried, including real CG coordinates and a map in which 40% of the residues have no bead (the unguided residues need the noise levels above ~100 Å to settle: 3-4 Å off at 125, 9-10 Å off at 40).
   - 60 Å is enough when every residue is in a bead (about 101 steps; three seeds, C-alpha 1.06-1.18 Å) and is a small speedup. 40 Å worked on the pentamer with a bead per five residues and fails with unmapped residues; 20 Å blew up on the dimer. A warning is raised when `start_noise` < 100 and residues have no bead.
   - The saving is smaller than the step count suggests: a run costs about 70-150 s of fixed work (model load, featurizing, trunk) plus about 1-1.4 s per step.
2. **`bead_gain_n_ref=5` (per-bead gain).** The gradient of the Gaussian on atom i of a bead with n atoms is `w r / (sigma^2 n)`, so a bead centre moves by `w r / (sigma^2 n)`: single-atom beads were pulled 11x harder than the dimer's 11-atom beads and 36x harder than IP6, which is what blew up the pentamer with one atom per bead. Each bead's guidance term is multiplied by `n_eff / n_ref` (`n_eff = 1 / sum W_ki^2`), so every bead centre moves by `w r / (sigma^2 n_ref)`. One global `n_ref` for all beads (5 worked; 10 was weaker, 3 tighter), `sigma` stays its own parameter, and the energy that feeds the resampling weights is not changed.
3. **`vdw_late_steps=10`.** Boltz's VDWOverlap term (weight `vdw_weight=1`) acts in the last 10 guided steps (the final step is never guided), a step count that does not depend on the run length. It removed the small overlaps that remain at the end (IP6 closest approach to the protein 0.28 -> 2.5 Å, clashes 34 -> 4, rings of the free chain against a fixed halo 49 -> 0) and changed neither the fit nor the fixed atoms (drift 0.00). Early VDW is still harmful, see below.

What was tested: the pentamer with a bead per five residues and with single-atom beads (roundtrip from the all-atom structure, 3-6 seeds each, with and without IP6), the pentamer from real CG coordinates (2 seeds), and the M-protein dimer with one free and one fixed chain (3 seeds). What was not: DNA, lipids, membranes, long chains, more than one fixed chain, and any system with many more beads than ~650.

### What we learned about physical potentials (VDWOverlap) in the sampler
Only the late VDW term above is on by default; other physical potentials are not used unless you pass them in `extra_potentials`. Measured on the M-protein dimer (one free chain next to one fixed chain, 3 seeds per setting, so small samples; deterministic replays make single seeds reproducible):
- **VDWOverlap guidance switched on early breaks the pose.** On from step 0 it failed in both seeds tested even at the stock strength (0.125): the free chain ended 7.8 and 18.0 Å off with 33 and 123 clashes. On only in the last 40% of the steps (Boltz's stock schedule) it was clean, and 1.0 in that late window (8× stronger) was also clean in 2 of 2 seeds. So timing matters, not strength.
- **It is not a divergence problem.** The raw per-atom guidance stayed at about 6 or less (one unit per overlapping pair). The early-on runs pushed hundreds of atoms by 4–5 Å per step while the predicted structure was still forming, against 0.4–0.7 Å in the late phase.
- A cap on the per-atom push (1 Å) partly rescued the early-on runs (10.5 → 4.6 Å and 4.4 → 2.0 Å) but is a backstop, not a fix.
- **With no physical potentials and the alignment fix, 6 of 6 runs were clean** (free chain 2–3.5 Å from the truth, truth or previously predicted fixed chain), with up to 13 interface clashes that a frozen-fixed-atoms, bead-restrained OpenMM minimization removed (13 → 0 and 12 → 0 on the two worst, beads within 0.1 Å, fixed atoms unmoved, helices preserved). That minimization is not part of this package.
- If you use VDW, use it only late (the last 40% of the steps or later) and consider capping its per-atom push. We do not recommend it on from the start.


## Running Boltz-2 conditional on arbitrary Bayesian likelihoods
We have implemented an interface that allows users to condition protein structure predictions on arbitrary constraints within Boltz-2. To do this, we adopt a Bayesian framework where the Boltz-2 foundation model is treated as a prior. The user then designs a likelihood function which expresses some relation between the atomic coordinates of the structure and the desired constraint or property. With this input, our modified form of Boltz-2 will run twisted diffusion to draw samples from the posterior distribution. If you use this code for your applications, please cite our paper [Bayesian-Steered Structure Prediction of Mechanical Biomoleculues Using Twisted Diffusion](https://www.biorxiv.org/cgi/content/short/2026.05.11.724187v1).

```bibtex
@article{Klaus2026.05.11.724187,
  title={Bayesian-Steered Structure Prediction of Mechanical Biomolecules Using Twisted Diffusion},
  author={Klaus, Colin and Sotomayor, Marcos},
  journal={bioRxiv},
  year={2026},
}
```

To install our version of Boltz-2, we recommend creating and activating a fresh python environment, then running
```
conda install python=3.11 pip jupyterlab
pip install mdanalysis
pip install -e .[cuda]
```
which will install the packages needed to run Boltz-2 in editable mode so that the software reads updates to the Bayesian-steering likelihood. Jupyterlab is used to run an auxilliary notebook we have created for extracting atom indices, and mdanalysis is used by `src/boltz/colvars/mdanalysis_writedcd.py` to convert the pdb files that are optionally generated along diffusion trajectories into a dcd trajectory.

To design a custom Bayesian-steering likelihood, users will first need to extract the indices for the atoms in selections that are subject to the constraints. We have created a Jupyter notebook `src/boltz/Boltz2AtomsIds.ipynb` for this purpose. In the first section of the notebook, the user only needs to specify the file paths to the sequence file, given as either a fasta or yaml, and the path to an output directory that should match the output directory Boltz-2 creates at runtime with these inputs. It is recommended that this directory should not exist already when running this notebook. Upon running, the jupyter notebook will recreate Boltz-2's internal representation of the residues specified by the atom indices which belong to them. These lists may be used to extract the relevant atom indices that are needed to define the constraints. In the second section of the notebook, a `connected_atom_index.pt` file is generated in the Boltz-2 home directory. The user only needs to specify the first residue index of each chain in the appropriate notebook cell to correctly generate this file, although if ligands are also present users should make sure that these are not included in the index range used for generation of the `pt` file. The notebook creates a pytorch tensor which records C-N bonded atoms along the backbone. That section may also be modified by a user to instead create a pytorch tensor with the 3' oxygen and the 5' phosphate atoms forming the DNA phosphodiester bond, for example, or any other list of indices desired for an application. At runtime during diffusion these bonds are included into the `connected_atom_index` used by Boltz-2's `ConnectionsPotential` class when the `--use_potentials` flag is passed at the command line to enforce that these atoms should not be unphysically far apart.

Next users will need to define the Bayesian-steering likelihood analytically. For this purpose, we have created a `src/boltz/colvars/colvars.py` file. Inside that file there is a `BayesianPotential` class. Users should modify the function body of the `compute_variable` method to define the function of the atomic coordinates which is being constrained. For example, this function could be a distance between the centers of mass of two atom selections. The actual likelihood function is then defined in the function body of the `compute_function` method. The output of `compute_variable` is available to `compute_function` as its first passed argument. It is important to note that one does not enter the likelihood directly, but instead enters the negative log of the likelihood function as this is more consistent with a potential energy which is what Boltz-2 expects for subclasses of its `Potential` class. In more formal notation, the `compute_function` method should compute `-ln p(xi0|x0)`, where `x0` is the atomic coordinates `coords` variable and `xi0` is the observed variable in the likelihood used to condition the posterior. For example, if `xi` is normally distributed about some function of the coordinates `f(x0)`, then this potential becomes a harmonic restraint upon `f(x0)` with a center given by `xi0`.

> Note: at the present, we do not recommend running affinity predictions in tandem with colvar biasing. The compatibility of these features will be investigated in future releases.

The remaining sections that follow are instructions from the original Boltz-2 repository before we added conditioning by arbitrary Bayesian likelihoods.

<div align="center">
<br>

[Boltz-1](https://doi.org/10.1101/2024.11.19.624167) | [Boltz-2](https://doi.org/10.1101/2025.06.14.659707) |
[Slack](https://boltz.bio/join-slack) <br> <br>
</div>

## Introduction

Boltz is a family of models for biomolecular interaction prediction. Boltz-1 was the first fully open source model to approach AlphaFold3 accuracy. Our latest work Boltz-2 is a new biomolecular foundation model that goes beyond AlphaFold3 and Boltz-1 by jointly modeling complex structures and binding affinities, a critical component towards accurate molecular design. Boltz-2 is the first deep learning model to approach the accuracy of physics-based free-energy perturbation (FEP) methods, while running 1000x faster — making accurate in silico screening practical for early-stage drug discovery.

All the code and weights are provided under MIT license, making them freely available for both academic and commercial uses. For more information about the model, see the [Boltz-1](https://doi.org/10.1101/2024.11.19.624167) and [Boltz-2](https://doi.org/10.1101/2025.06.14.659707) technical reports. To discuss updates, tools and applications join our [Slack channel](https://boltz.bio/join-slack).

## Installation

> Note: we recommend installing boltz in a fresh python environment

Install boltz with PyPI (recommended):

```
pip install boltz[cuda] -U
```

or directly from GitHub for daily updates:

```
git clone https://github.com/jwohlwend/boltz.git
cd boltz; pip install -e .[cuda]
```

If you are installing on CPU-only or non-CUDA GPus hardware, remove `[cuda]` from the above commands. Note that the CPU version is significantly slower than the GPU version.

## Inference

You can run inference using Boltz with:

```
boltz predict input_path --use_msa_server
```

`input_path` should point to a YAML file, or a directory of YAML files for batched processing, describing the biomolecules you want to model and the properties you want to predict (e.g. affinity). To see all available options: `boltz predict --help` and for more information on these input formats, see our [prediction instructions](docs/prediction.md). By default, the `boltz` command will run the latest version of the model.


### Binding Affinity Prediction
There are two main predictions in the affinity output: `affinity_pred_value` and `affinity_probability_binary`. They are trained on largely different datasets, with different supervisions, and should be used in different contexts. The `affinity_probability_binary` field should be used to detect binders from decoys, for example in a hit-discovery stage. It's value ranges from 0 to 1 and represents the predicted probability that the ligand is a binder. The `affinity_pred_value` aims to measure the specific affinity of different binders and how this changes with small modifications of the molecule. This should be used in ligand optimization stages such as hit-to-lead and lead-optimization. It reports a binding affinity value as `log(IC50)`, derived from an `IC50` measured in `μM`. More details on how to run affinity predictions and parse the output can be found in our [prediction instructions](docs/prediction.md).

## Authentication to MSA Server

When using the `--use_msa_server` option with a server that requires authentication, you can provide credentials in one of two ways. More information is available in our [prediction instructions](docs/prediction.md).
 
## Evaluation

⚠️ **Coming soon: updated evaluation code for Boltz-2!**

To encourage reproducibility and facilitate comparison with other models, on top of the existing Boltz-1 evaluation pipeline, we will soon provide the evaluation scripts and structural predictions for Boltz-2, Boltz-1, Chai-1 and AlphaFold3 on our test benchmark dataset, and our affinity predictions on the FEP+ benchmark, CASP16 and our MF-PCBA test set.

![Affinity test sets evaluations](docs/pearson_plot.png)
![Test set evaluations](docs/plot_test_boltz2.png)


## Training

⚠️ **Coming soon: updated training code for Boltz-2!**

If you're interested in retraining the model, currently for Boltz-1 but soon for Boltz-2, see our [training instructions](docs/training.md).


## Contributing

We welcome external contributions and are eager to engage with the community. Connect with us on our [Slack channel](https://boltz.bio/join-slack) to discuss advancements, share insights, and foster collaboration around Boltz-2.

On recent NVIDIA GPUs, Boltz leverages the acceleration provided by [NVIDIA  cuEquivariance](https://developer.nvidia.com/cuequivariance) kernels. Boltz also runs on Tenstorrent hardware thanks to a [fork](https://github.com/moritztng/tt-boltz) by Moritz Thüning.

## License

Our model and code are released under MIT License, and can be freely used for both academic and commercial purposes.


## Cite

If you use this code or the models in your research, please cite the following papers:

```bibtex
@article{passaro2025boltz2,
  author = {Passaro, Saro and Corso, Gabriele and Wohlwend, Jeremy and Reveiz, Mateo and Thaler, Stephan and Somnath, Vignesh Ram and Getz, Noah and Portnoi, Tally and Roy, Julien and Stark, Hannes and Kwabi-Addo, David and Beaini, Dominique and Jaakkola, Tommi and Barzilay, Regina},
  title = {Boltz-2: Towards Accurate and Efficient Binding Affinity Prediction},
  year = {2025},
  doi = {10.1101/2025.06.14.659707},
  journal = {bioRxiv}
}

@article{wohlwend2024boltz1,
  author = {Wohlwend, Jeremy and Corso, Gabriele and Passaro, Saro and Getz, Noah and Reveiz, Mateo and Leidal, Ken and Swiderski, Wojtek and Atkinson, Liam and Portnoi, Tally and Chinn, Itamar and Silterra, Jacob and Jaakkola, Tommi and Barzilay, Regina},
  title = {Boltz-1: Democratizing Biomolecular Interaction Modeling},
  year = {2024},
  doi = {10.1101/2024.11.19.624167},
  journal = {bioRxiv}
}
```

In addition if you use the automatic MSA generation, please cite:

```bibtex
@article{mirdita2022colabfold,
  title={ColabFold: making protein folding accessible to all},
  author={Mirdita, Milot and Sch{\"u}tze, Konstantin and Moriwaki, Yoshitaka and Heo, Lim and Ovchinnikov, Sergey and Steinegger, Martin},
  journal={Nature methods},
  year={2022},
}
```
