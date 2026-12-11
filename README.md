# Qiskit Nature

[![License](https://img.shields.io/github/license/Qiskit/qiskit-nature.svg?style=popout-square)](https://opensource.org/licenses/Apache-2.0)<!--- long-description-skip-begin -->[![Build Status](https://github.com/qiskit-community/qiskit-nature/workflows/Nature%20Unit%20Tests/badge.svg?branch=main)](https://github.com/qiskit-community/qiskit-nature/actions?query=workflow%3A"Nature%20Unit%20Tests"+branch%3Amain+event%3Apush)[![](https://img.shields.io/github/release/Qiskit/qiskit-nature.svg?style=popout-square)](https://github.com/qiskit-community/qiskit-nature/releases)[![](https://img.shields.io/pypi/dm/qiskit-nature.svg?style=popout-square)](https://pypi.org/project/qiskit-nature/)[![Coverage Status](https://coveralls.io/repos/github/Qiskit/qiskit-nature/badge.svg?branch=main)](https://coveralls.io/github/Qiskit/qiskit-nature?branch=main)<!--- long-description-skip-end -->

> [!WARNING]
> **Qiskit Nature is no longer maintained**.
> While you may continue to use it, or extend it by forking the repository, under the Apache 2.0 license, please note that it is provided as-is and without support.
> See the [replacement guide](#replacement-guide) for maintained alternatives.

**Qiskit Nature** is an open-source framework which supports solving quantum mechanical natural
science problems using quantum computing algorithms. This includes finding ground and excited
states of electronic and vibrational structure problems, measuring the dipole moments of molecular
systems, solving the Ising and Fermi-Hubbard models on lattices, and much more.

![Qiskit Nature Design](./docs/images/overview.png)

The code comprises various modules revolving around:

- data loading from chemistry drivers or file formats
- second-quantized operator construction and manipulation
- translating from the second-quantized to the qubit space
- a quantum circuit library of natural science targeted ansatze
- natural science specific algorithms and utilities to make the use of
  algorithms from [Qiskit Algorithms](https://qiskit-community.github.io/qiskit-algorithms/) easier
- and much more

## Replacement guide

Most of the electronic-structure and lattice functionality of Qiskit Nature has a maintained
counterpart among the [Qiskit tools](https://quantum.cloud.ibm.com/docs/en/guides/tools-index), mainly
[Qiskit Fermions](https://quantum.cloud.ibm.com/docs/tools/qiskit-fermions),
[Qiskit Bosons](https://quantum.cloud.ibm.com/docs/tools/qiskit-bosons),
[ffsim](https://qiskit.github.io/ffsim/) and
[Qiskit addon utilities](https://qiskit.github.io/qiskit-addon-utils/).
These are not drop-in replacements: the APIs differ and there are no automatic converters.
Features not listed here (for example, vibrational structure problems) have no maintained replacement.

### Operators

| Qiskit Nature | Replacement | Notes |
|--|--|--|
| [`FermionicOp`](https://qiskit-community.github.io/qiskit-nature/stubs/qiskit_nature.second_q.operators.FermionicOp.html) | [`qiskit_fermions.operators.FermionOperator`](https://quantum.cloud.ibm.com/docs/api/qiskit-fermions/operators-fermion-operator), [`ffsim.FermionOperator`](https://qiskit.github.io/ffsim/api/stubs/ffsim.FermionOperator.html) | |
| [`MajoranaOp`](https://qiskit-community.github.io/qiskit-nature/stubs/qiskit_nature.second_q.operators.MajoranaOp.html) | [`qiskit_fermions.operators.MajoranaOperator`](https://quantum.cloud.ibm.com/docs/api/qiskit-fermions/operators-majorana-operator) | |
| [`BosonicOp`](https://qiskit-community.github.io/qiskit-nature/stubs/qiskit_nature.second_q.operators.BosonicOp.html) | [`qiskit_bosons.operators.BosonOperator`](https://quantum.cloud.ibm.com/docs/api/qiskit-bosons/operators-boson-operator) | |
| [`ElectronicIntegrals`](https://qiskit-community.github.io/qiskit-nature/stubs/qiskit_nature.second_q.operators.ElectronicIntegrals.html) | [`ffsim.MolecularHamiltonian`](https://qiskit.github.io/ffsim/api/stubs/ffsim.MolecularHamiltonian.html) | |
| [`commutators`](https://qiskit-community.github.io/qiskit-nature/apidocs/qiskit_nature.second_q.operators.commutators.html) | [`qiskit_fermions.operators.library.commutator`](https://quantum.cloud.ibm.com/docs/api/qiskit-fermions/operators-library-commutator), [`qiskit_bosons.operators.library.commutator`](https://quantum.cloud.ibm.com/docs/api/qiskit-bosons/operators-library-commutator) | `anti_commutator` and `double_commutator` are also available |

### Mappers

| Qiskit Nature | Replacement | Notes |
|--|--|--|
| [`JordanWignerMapper`](https://qiskit-community.github.io/qiskit-nature/stubs/qiskit_nature.second_q.mappers.JordanWignerMapper.html) | [`qiskit_fermions.mappers.library.jordan_wigner`](https://quantum.cloud.ibm.com/docs/api/qiskit-fermions/mappers-library-jordan-wigner), [`ffsim.qiskit.jordan_wigner`](https://qiskit.github.io/ffsim/api/stubs/ffsim.qiskit.jordan_wigner.html) | |
| [`ParityMapper`](https://qiskit-community.github.io/qiskit-nature/stubs/qiskit_nature.second_q.mappers.ParityMapper.html) | [`qiskit_fermions.mappers.TernaryTree`](https://quantum.cloud.ibm.com/docs/api/qiskit-fermions/mappers-ternary-tree) | A chain along `"X"` is the parity encoding |
| [`BravyiKitaevMapper`](https://qiskit-community.github.io/qiskit-nature/stubs/qiskit_nature.second_q.mappers.BravyiKitaevMapper.html) | [`qiskit_fermions.mappers.TernaryTree`](https://quantum.cloud.ibm.com/docs/api/qiskit-fermions/mappers-ternary-tree) | Built by hand, see the [mappers guide](https://quantum.cloud.ibm.com/docs/tools/qiskit-fermions/guides/mappers) |
| [`TernaryTreeMapper`](https://qiskit-community.github.io/qiskit-nature/stubs/qiskit_nature.second_q.mappers.TernaryTreeMapper.html) | [`qiskit_fermions.mappers.library.ternary_tree`](https://quantum.cloud.ibm.com/docs/api/qiskit-fermions/mappers-library-ternary-tree) | Arbitrary trees, see [`TernaryTreeEncoding`](https://quantum.cloud.ibm.com/docs/api/qiskit-fermions/mappers-ternary-tree-encoding) |
| [`TaperedQubitMapper`](https://qiskit-community.github.io/qiskit-nature/stubs/qiskit_nature.second_q.mappers.TaperedQubitMapper.html) | [`qiskit.quantum_info.Z2Symmetries`](https://quantum.cloud.ibm.com/docs/api/qiskit/qiskit.quantum_info.Z2Symmetries) | |
| [`BosonicLinearMapper`](https://qiskit-community.github.io/qiskit-nature/stubs/qiskit_nature.second_q.mappers.BosonicLinearMapper.html) | [`qiskit_bosons.mappers.library.occupation_encoding`](https://quantum.cloud.ibm.com/docs/api/qiskit-bosons/mappers-library-occupation-encoding) | Unary [`LevelSpec`](https://quantum.cloud.ibm.com/docs/api/qiskit-bosons/mappers-level-spec) |
| [`BosonicLogarithmicMapper`](https://qiskit-community.github.io/qiskit-nature/stubs/qiskit_nature.second_q.mappers.BosonicLogarithmicMapper.html) | [`qiskit_bosons.mappers.library.occupation_encoding`](https://quantum.cloud.ibm.com/docs/api/qiskit-bosons/mappers-library-occupation-encoding) | Binary (or Gray) [`LevelSpec`](https://quantum.cloud.ibm.com/docs/api/qiskit-bosons/mappers-level-spec) |

### Circuit library

| Qiskit Nature | Replacement | Notes |
|--|--|--|
| [`HartreeFock`](https://qiskit-community.github.io/qiskit-nature/stubs/qiskit_nature.second_q.circuit.library.HartreeFock.html) | [`qiskit_fermions.circuit.library.InitializeModes`](https://quantum.cloud.ibm.com/docs/api/qiskit-fermions/circuit-library-initialize-modes), [`ffsim.qiskit.PrepareHartreeFockJW`](https://qiskit.github.io/ffsim/api/stubs/ffsim.qiskit.PrepareHartreeFockJW.html) | `InitializeModes.from_hartree_fock` |
| [`SlaterDeterminant`](https://qiskit-community.github.io/qiskit-nature/stubs/qiskit_nature.second_q.circuit.library.SlaterDeterminant.html) | [`qiskit_fermions.circuit.library.PrepareSlaterDeterminant`](https://quantum.cloud.ibm.com/docs/api/qiskit-fermions/circuit-library-prepare-slater-determinant) | See also [`OrbitalRotation`](https://quantum.cloud.ibm.com/docs/api/qiskit-fermions/circuit-library-orbital-rotation) |
| [`UCC`](https://qiskit-community.github.io/qiskit-nature/stubs/qiskit_nature.second_q.circuit.library.UCC.html), [`UCCSD`](https://qiskit-community.github.io/qiskit-nature/stubs/qiskit_nature.second_q.circuit.library.UCCSD.html) | [`qiskit_fermions.circuit.library.UCC`](https://quantum.cloud.ibm.com/docs/api/qiskit-fermions/circuit-library-ucc) | Takes an ffsim operator such as [`ffsim.UCCSDOpRestricted`](https://qiskit.github.io/ffsim/api/stubs/ffsim.UCCSDOpRestricted.html); see also [`UCJ`](https://quantum.cloud.ibm.com/docs/api/qiskit-fermions/circuit-library-ucj) |

### Drivers, formats and transformers

| Qiskit Nature | Replacement | Notes |
|--|--|--|
| [`PySCFDriver`](https://qiskit-community.github.io/qiskit-nature/stubs/qiskit_nature.second_q.drivers.PySCFDriver.html) | [`ffsim.MolecularData`](https://qiskit.github.io/ffsim/api/stubs/ffsim.MolecularData.html) | Run PySCF directly, then `MolecularData.from_scf` |
| [`FCIDump`](https://qiskit-community.github.io/qiskit-nature/stubs/qiskit_nature.second_q.formats.fcidump.FCIDump.html) | [`ffsim.MolecularData`](https://qiskit.github.io/ffsim/api/stubs/ffsim.MolecularData.html), [`qiskit_fermions.operators.library.FCIDump`](https://quantum.cloud.ibm.com/docs/api/qiskit-fermions/operators-library-fci-dump) | `MolecularData.from_fcidump` / `to_fcidump` |
| [`ActiveSpaceTransformer`](https://qiskit-community.github.io/qiskit-nature/stubs/qiskit_nature.second_q.transformers.ActiveSpaceTransformer.html), [`FreezeCoreTransformer`](https://qiskit-community.github.io/qiskit-nature/stubs/qiskit_nature.second_q.transformers.FreezeCoreTransformer.html) | [`ffsim.MolecularData`](https://qiskit.github.io/ffsim/api/stubs/ffsim.MolecularData.html) | `MolecularData.from_scf(scf, active_space=...)` |
| [`ElectronicStructureProblem`](https://qiskit-community.github.io/qiskit-nature/stubs/qiskit_nature.second_q.problems.ElectronicStructureProblem.html) | [`ffsim.MolecularData`](https://qiskit.github.io/ffsim/api/stubs/ffsim.MolecularData.html) | |

### Hamiltonians

| Qiskit Nature | Replacement | Notes |
|--|--|--|
| [`FermiHubbardModel`](https://qiskit-community.github.io/qiskit-nature/stubs/qiskit_nature.second_q.hamiltonians.FermiHubbardModel.html) | [`ffsim.fermi_hubbard_1d`](https://qiskit.github.io/ffsim/api/stubs/ffsim.fermi_hubbard_1d.html), [`ffsim.fermi_hubbard_2d`](https://qiskit.github.io/ffsim/api/stubs/ffsim.fermi_hubbard_2d.html) | |
| [`IsingModel`](https://qiskit-community.github.io/qiskit-nature/stubs/qiskit_nature.second_q.hamiltonians.IsingModel.html), [`HeisenbergModel`](https://qiskit-community.github.io/qiskit-nature/stubs/qiskit_nature.second_q.hamiltonians.HeisenbergModel.html) | [`qiskit_addon_utils.problem_generators.generate_xyz_hamiltonian`](https://qiskit.github.io/qiskit-addon-utils/stubs/qiskit_addon_utils.problem_generators.generate_xyz_hamiltonian.html) | The lattice is given as a coupling map or graph |

### Properties

| Qiskit Nature | Replacement | Notes |
|--|--|--|
| [`ParticleNumber`](https://qiskit-community.github.io/qiskit-nature/stubs/qiskit_nature.second_q.properties.ParticleNumber.html) | [`ffsim.number_operator`](https://qiskit.github.io/ffsim/api/stubs/ffsim.number_operator.html) | |
| [`AngularMomentum`](https://qiskit-community.github.io/qiskit-nature/stubs/qiskit_nature.second_q.properties.AngularMomentum.html) | [`ffsim.s_squared_operator`](https://qiskit.github.io/ffsim/api/stubs/ffsim.s_squared_operator.html) | |
| [`Magnetization`](https://qiskit-community.github.io/qiskit-nature/stubs/qiskit_nature.second_q.properties.Magnetization.html) | [`ffsim.s_z_operator`](https://qiskit.github.io/ffsim/api/stubs/ffsim.s_z_operator.html) | |
| [`ElectronicDensity`](https://qiskit-community.github.io/qiskit-nature/stubs/qiskit_nature.second_q.properties.ElectronicDensity.html) | [`ffsim.rdms`](https://qiskit.github.io/ffsim/api/stubs/ffsim.rdms.html) | |

### Algorithms

| Qiskit Nature | Replacement | Notes |
|--|--|--|
| [`GroundStateEigensolver`](https://qiskit-community.github.io/qiskit-nature/stubs/qiskit_nature.second_q.algorithms.GroundStateEigensolver.html) | [Sample-based quantum diagonalization (SQD)](https://quantum.cloud.ibm.com/docs/tools/qiskit-addon-sqd) | A different method: sample a [`UCJ`](https://quantum.cloud.ibm.com/docs/api/qiskit-fermions/circuit-library-ucj) ansatz (for example, [`ffsim.UCJOpSpinBalanced`](https://qiskit.github.io/ffsim/api/stubs/ffsim.UCJOpSpinBalanced.html)) and diagonalize in a subspace |
| [`MP2InitialPoint`](https://qiskit-community.github.io/qiskit-nature/stubs/qiskit_nature.second_q.algorithms.initial_points.MP2InitialPoint.html) | [`ffsim.MolecularData`](https://qiskit.github.io/ffsim/api/stubs/ffsim.MolecularData.html) | `MolecularData.run_mp2` / `run_ccsd` amplitudes initialize UCJ ansätze |

## Installation

We encourage installing Qiskit Nature via the pip tool (a python package manager).

```bash
pip install qiskit-nature
```

**pip** will handle all dependencies automatically and you will always install the latest
(and well-tested) version.

If you want to work on the very latest work-in-progress versions, either to try features ahead of
their official release or if you want to contribute to Qiskit Nature, then you can install from source.
To do this follow the instructions in the
 [documentation](https://qiskit-community.github.io/qiskit-nature/getting_started.html#installation).

### Optional Installs

To run chemistry experiments using Qiskit Nature, it is recommended that you install
a classical computation chemistry software program/library interfaced by Qiskit.
Several, as listed below, are supported, and while logic to interface these programs is supplied by
Qiskit Nature via the above pip installation, the dependent programs/libraries themselves need
to be installed separately.

- [Gaussian 16&trade;](https://qiskit-community.github.io/qiskit-nature/apidocs/qiskit_nature.second_q.drivers.gaussiand.html), a commercial chemistry program
- [PSI4](https://qiskit-community.github.io/qiskit-nature/apidocs/qiskit_nature.second_q.drivers.psi4d.html), a chemistry program that exposes a Python interface allowing for accessing internal objects
- [PySCF](https://qiskit-community.github.io/qiskit-nature/apidocs/qiskit_nature.second_q.drivers.pyscfd.html), an open-source Python chemistry program

The above codes can be used in a very limited fashion through Qiskit Nature.
While this is useful for getting started and testing purposes, a better experience can be had in the reversed order of responsibility.
That is, in a setup where the classical code runs the Qiskit Nature components.
Such an integration currently exists for the following packages:

- PySCF via [qiskit-nature-pyscf](https://qiskit-community.github.io/qiskit-nature-pyscf/)

If you are interested in using Psi4, we are actively looking for help to get started on a similar integration in [qiskit-nature-psi4](https://github.com/qiskit-community/qiskit-nature-psi4).

Additionally, you may find the following optional dependencies useful:

- [sparse](https://github.com/pydata/sparse/), a library for sparse multi-dimensional arrays. When installed, Qiskit Nature can leverage this to reduce the memory requirements of your calculations.
- [opt_einsum](https://github.com/dgasmith/opt_einsum), a tensor contraction order optimizer for `np.einsum`.

## Creating Your First Chemistry Programming Experiment in Qiskit

Check our [getting started page](https://qiskit-community.github.io/qiskit-nature/getting_started.html)
for a first example on how to use Qiskit Nature.

### Further examples

Learning path notebooks may be found in the
[Nature Tutorials](https://qiskit-community.github.io/qiskit-nature/tutorials/index.html) section
of the documentation and are a great place to start.


----------------------------------------------------------------------------------------------------


## Contribution Guidelines

If you'd like to contribute to Qiskit, please take a look at our
[contribution guidelines](https://github.com/qiskit-community/qiskit-nature/blob/main/CONTRIBUTING.md).
This project adheres to Qiskit's [code of conduct](https://github.com/qiskit-community/qiskit-nature/blob/main/CODE_OF_CONDUCT.md).
By participating, you are expected to uphold this code.

We use [GitHub issues](https://github.com/qiskit-community/qiskit-nature/issues) for tracking requests and bugs. Please
[join the Qiskit Slack community](https://qisk.it/join-slack)
for discussion and simple questions.
For questions that are more suited for a forum, we use the **Qiskit** tag in [Stack Overflow](https://stackoverflow.com/questions/tagged/qiskit).

## Authors and Citation

Qiskit Nature was inspired, authored and brought about by the collective work of a team of researchers.
Qiskit Nature continues to grow with the help and work of
[many people](https://github.com/qiskit-community/qiskit-nature/graphs/contributors), who contribute
to the project at different levels.
If you use Qiskit Nature, please cite the following references:

- Qiskit, as per the provided [BibTeX file](https://github.com/Qiskit/qiskit/blob/main/CITATION.bib).
- Qiskit Nature, as per https://doi.org/10.5281/zenodo.7828767

## License

This project uses the [Apache License 2.0](https://github.com/qiskit-community/qiskit-nature/blob/main/LICENSE.txt).

However there is some code that is included under other licensing as follows:

* The [Gaussian 16 driver](https://github.com/qiskit-community/qiskit-nature/tree/main/qiskit_nature/second_q/drivers/gaussiand) in `qiskit-nature`
  contains [work](https://github.com/qiskit-community/qiskit-nature/tree/main/qiskit_nature/second_q/drivers/gaussiand/gauopen) licensed under the
  [Gaussian Open-Source Public License](https://github.com/qiskit-community/qiskit-nature/blob/main/qiskit_nature/second_q/drivers/gaussiand/gauopen/LICENSE.txt).
