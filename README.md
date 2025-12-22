# MBGCN: Multi-view Block-wise Graph Convolutional Networks on Large-scale Graphs

## Dependencies
We apply several specific python libraries, install them if you want to run.
```shell
uv pip sync pylock.py312cu124.toml
```

## Overview
Here, we provide an implementation of ASGCN in pytorch.
The structure of the repository is organized as follows:
* `config/`: contains the configuration files for the model.
* `data/`: contains the original data but does not contain datasets larger than 100 MB.
* `datasetscode/`: contains the code for loading and processing the data.
* `models/`: contains the implementation of the model.
* `mytool`: contains the tool scripts.
* `run.py`: contains the main function for the project.

## Usage
In order to reproduce the presented performance,
it is necessary to execute the following command from the command line.
The configuration file should be selected
according to the specific dataset.
```shell
python run.py run -cps config/NGs.yaml -rt 5
```
At the end of the run, the `temp_result/` directory will appear,
and the results of the run are stored in the `conf.yaml` file (e.g., `temp_result/NGs/conf.yaml`).

## Citation
Cite our paper if you use this code in your own work:
```
@article{xuMBGCNMultiviewBlockwise2025,
  title = {{{MBGCN}}: {{Multi-view}} Block-Wise Graph Convolutional Networks on Large-Scale Graphs},
  author = {Xu, Zhiyong and Chen, Yuhong and Zou, Ying and Du, Shide and Chen, Yan and Wang, Shiping},
  year = 2025,
  journal = {IEEE Transactions on Image Processing},
  volume = {34},
  pages = {8285--8300},
}
```