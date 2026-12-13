# Renting the GPU, step by step

Robot: GR1T2 with a fixed base. Demos: the current set (no re-recording).

## Before (free)
1. Laptop, once: make a key with `ssh-keygen -t ed25519 -f $HOME\.ssh\runpod`, then paste the content of `runpod.pub` (never the file without `.pub`) into RunPod > Settings > SSH public keys.

## Rent
2. Storage > New network volume: 100 GB in a data centre that has the A40 (CA-MTL-1). **Billing starts here.**
3. Deploy a pod with that volume:
   - 1 x A40, Secure Cloud, on-demand
   - Template: a RunPod PyTorch one with Ubuntu 22.04 or 24.04
   - Container disk 60 GB, network volume at `/workspace`
   - Environment variable `NVIDIA_DRIVER_CAPABILITIES` = `all`
   - TCP port 22 exposed; CUDA version filter 13.0 or newer
4. Pod page > Connect > "SSH over exposed TCP" shows the address and port. From the laptop: `ssh -i $HOME\.ssh\runpod -p PORT root@ADDRESS`

## Set up (on the pod)
```
git clone https://github.com/U-m-4r/codered.git /workspace/codered
bash /workspace/codered/pod/setup.sh
```
Laptop, in the repo folder: `pod\copy.ps1 upload -Address ADDRESS -Port PORT`

## Try, then run (on the pod)
```
bash /workspace/codered/pod/check.sh        # short trial: prints the real time per step. If it fails, terminate and fix on the laptop
bash /workspace/codered/pod/run.sh          # train B and C, test A, B, C, write the reports. Keeps going if the laptop disconnects
bash /workspace/codered/pod/run.sh status
```
`run.sh --terminate` also deletes the pod when finished or failed. The network volume and everything in `/workspace` stay.

## After
- Laptop: `pod\copy.ps1 download ...` (results, videos), then `pod\copy.ps1 weights ...` (trained brains, about 11 GB).
- Terminate the pod. Delete the network volume only after both copies have arrived: that cannot be undone.

## Notes
- Package versions in `*.lock.txt` are the laptop's. GR00T runs without flash-attn (PyTorch's own attention instead), on both laptop and pod.
- Setup can be started again at any time. On a new pod with the same volume it only adds the system packages.
