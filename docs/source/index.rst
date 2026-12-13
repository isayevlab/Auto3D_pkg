.. Auto3D documentation master file.

Welcome to Auto3D's documentation!
==================================

.. note::
   **Auto3D 4.0**: The default potential is ``aimnet2`` (case-insensitive alias
   ``AIMNET``). Specialized AIMNet2 registry models (``aimnet2-2025``,
   ``aimnet2-nse``, ``aimnet2-pd``) are also available -- run
   ``auto3d models list``. Upgrading from 3.x? See :doc:`migration-4.0`.

**Auto3D**
==========

.. image:: https://img.shields.io/badge/pypi-url-informational
   :target: https://pypi.org/project/Auto3D/
   :alt: pypi_link

.. image:: https://img.shields.io/pypi/v/Auto3D
   :alt: PyPI

.. image:: https://img.shields.io/pypi/dm/Auto3D
   :alt: PyPI - Downloads

.. image:: https://img.shields.io/pypi/l/Auto3D
   :alt: PyPI - License

.. raw:: html

   <img width="1109" alt="image" src="https://user-images.githubusercontent.com/60156077/180329514-c72d7b92-91a8-431b-9339-1445d5cacd20.png">

Introduction
============

**Auto3D** is a Python package for generating low-energy 3D conformers from
SMILES, SDF files, or in-memory RDKit molecules. It automates tautomer and
stereoisomer enumeration, 3D embedding, batched neural-network-potential
geometry optimization (AIMNet2, ANI2x, ANI2xt, or pluggable custom potentials),
native ASE-free ideal-gas RRHO/qRRHO thermochemistry, duplicate removal, and
energy ranking. Auto3D is first-class both as a Python library and as a
command-line tool.


Contents
========

.. toctree::
   :maxdepth: 2
   :caption: Getting Started

   installation
   migration-4.0
   usage
   cli
   advanced_usage
   howto/index

.. toctree::
   :maxdepth: 2
   :caption: Basic Tutorials

   example/quickstart
   example/tutorial
   example/performance_tuning
   example/large_scale_processing

.. toctree::
   :maxdepth: 2
   :caption: Drug Discovery

   example/virtual_screening
   example/tautomer_protomer_analysis
   example/stereochemistry
   example/docking_integration

.. toctree::
   :maxdepth: 2
   :caption: Computational Chemistry

   example/reaction_thermodynamics
   example/boltzmann_populations
   example/strain_energy
   example/molecular_descriptors

.. toctree::
   :maxdepth: 2
   :caption: Integration Workflows

   example/md_preparation
   example/qm_refinement

.. toctree::
   :maxdepth: 2
   :caption: Additional Examples

   example/single_point_energy
   example/geometry_optimization
   example/thermodynamic_calculation
   example/tautomer
   example/tautomer_with_userNNP
   example/using_custom_NNP

.. toctree::
   :maxdepth: 2
   :caption: Reference

   api
   citation
