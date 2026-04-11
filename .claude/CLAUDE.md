# Repository guidance for Claude Code

## Project overview
- This repo is used to learn a hypernetwork on the learning-based control policies in reinforcement learning tasks.
- The training contains mainly two stages.
    - 1. Refer to @autoencoder, the first stage trains an autoencoder to encode the control policy network weights into latent space.
    - 2. Refer to @main.py, the second stage trains the hypernetwork in the latent space.
- All training and testing are meant to run on Google TPUs using jax and FSDP.

## Rules
- Always start your responses/answers with calling me "Mr. Xing".
- Do not create readme files after finishing the task. Simply show me the implementation and the readme information at the end of the task completion.
- Do not write example usages into the function description.
- Do not use greek letters or non-ascii characters in the codes or comments.
- When modifying the features in @autoencoder, check if it will affect the following phase 2 training.
- All the python packages are managed using `uv`. When running python, make sure to use `uv run`, and use `uv add` when installing soma extra packages.
