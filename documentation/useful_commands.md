# Useful commands on GPU cloud

## SSH

Add the following to your `~/.ssh/config` in order to connect to the GPU cloud via VS Code's Remote Explorer:
```
Host otc
    HostName soofi.l3s.de
    User <your otc username>
    IdentityFile ~/.ssh/<add your otc key>
    IdentitiesOnly yes
 
Host telekom-gpu
    HostName 10.130.0.14
    User <your gpu cluster user>
    ProxyJump otc
    PubkeyAuthentication no
    PreferredAuthentications password
```

From the GPU cloud login node you can jump to any of the compute nodes (see `sudo sinfo`) via:
```bash
ssh <username>@<node_name>
# E.g.:
ssh tiruland@dgx-3nc-04-04
```

## Enroot

Currently, enroot images (aka .sqsh files) are stored in `/data/enroot/images/`. They were created with commands like this one:

```bash
sudo HTTP_PROXY='http://10.130.0.8:3128/' \
    HTTPS_PROXY='http://10.130.0.8:3128/' \
    enroot import \
    -o /data/enroot/images/nemo-26.02.sqsh \
    docker://nvcr.io#nvidia/nemo:26.02.00
```

You can use them in SLURM via the [Pyxis](https://github.com/NVIDIA/pyxis) plugin by adding the flags `--container-image=` and `--container-mounts=` in your srun commands or your #SBATCH specs:

```bash
#SBATCH --container-image=/data/enroot/images/hpc-benchmarks-25.09.sqsh
#SBATCH --container-mounts=/data/cache:/cache

# or

srun --container-image=/data/enroot/images/hpc-benchmarks-25.09.sqsh --container-mounts=/data/cache:/cache my_script.py
```

Alternatively, you can create a container from the image yourself and use that (e.g. also for local operations). A container can be created via:
```bash
sudo enroot create --name <container_name> /data/enroot/images/nemo-26.02.sqsh
```
NOTE: This container exists only on the node you created it. For containers being accesssable everywhere, we would need:
```bash
sudo ENROOT_DATA_PATH=/data/enroot/container enroot create --name nemotron-3-nano_on_3t_tokens /data/enroot/images/nemo-26.02.sqsh
```
This currently does not work.

However, such a local container is useful for interactive sessions:
```bash
sudo HTTP_PROXY='http://10.130.0.8:3128/' \
    HTTPS_PROXY='http://10.130.0.8:3128/' \
    enroot start \
    --rw \
    --mount /data/cache:/cache \
    nemotron-3-nano_on_3t_tokens \
    bash
```
NOTE: The `--rw` flag makes changes to the container persistent.

## SLURM

If a node in `sinfo` is in drain, restore it with:
```bash
# Detailed status of node
sudo scontrol show node <node_name>
# Restore node
sudo scontrol update NodeName=<node_name> State=RESUME
```

## Firewall & Proxy

For many applications, exporting
```bash
export HTTP_PROXY='http://10.130.0.8:3128/'
export HTTPS_PROXY='http://10.130.0.8:3128/'
```
works for using them through the proxy (e.g. enroot import from docker, Huggignface transformers model download).

For git use:
```bash
git clone https://github.com/Modalities/SoofiTraining.git --config "http.proxy=http://10.130.0.8:3128"
```

## Sudo Rights

Important: Run all SLURM commands with `sudo`!

List of applications with and without (those with `!`) sudo rights:
```bash
sudo -l
```

Under `/data` we have more `sudo` rights (might also be added to home directories). File operations like `rm` and `mkdir` work there if using absolute paths:
```bash
sudo mkdir -p /data/results/my_result_dir
sudo rm -rf /data/some/dir  # directory removal seems to only work with `f` set as
```

Useful edits of of your `~/.bashrc` file:
```bash
echo 'squeue() { sudo squeue "$@"; }' >> ~/.bashrc
echo 'sbatch() { sudo sbatch "$@"; }' >> ~/.bashrc
echo 'srun() { sudo srun "$@"; }' >> ~/.bashrc
echo 'sinfo() { sudo sinfo "$@"; }' >> ~/.bashrc
echo 'sacct() { sudo sacct "$@"; }' >> ~/.bashrc
echo 'scancel() { sudo scancel "$@"; }' >> ~/.bashrc

echo 'enroot() { sudo enroot "$@"; }' >> ~/.bashrc
```
Afterwards `source ~/.bashrc`.

It might even make sense to add the proxy to `~/.bashrc`:
```bash
export HTTP_PROXY='http://10.130.0.8:3128/'
export HTTPS_PROXY='http://10.130.0.8:3128/'
```

## Monitoring

To forward the live monitoring from OTC to your local machine, run
```bash
ssh -N -L 8081:10.130.0.7:8081 your.user@soofi.l3s.de
```

Afterwards, connect in your local browser to https://localhost:8081/base-view/
