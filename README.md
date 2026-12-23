# HIGGS classifier on a Kubernetes GPU cluster

Trains a PyTorch neural network to tell Higgs boson signals from background noise, using the [HIGGS dataset](https://archive.ics.uci.edu/dataset/280/higgs) of 11 million simulated particle collisions. The training runs in a Docker container as a Kubernetes job on the NRP Nautilus cluster.

## Results

The same code ran once on a GPU and once on a CPU, for five passes over 10 million examples:

| | GPU (GTX 1080 Ti) | CPU |
| --- | --- | --- |
| Accuracy on 1 million test examples | 77.1% | 77.2% |
| Training time | 16 min | 100 min |
| Loading the data | 3 min | 10 min |
| Total, without the download | 19 min | 112 min |

Training was about six times faster on the GPU. The network is small and the batches are prepared on the CPU by a single process, so data loading probably limits the GPU. Moving the data to the GPU first would be the next thing to try.

Full logs are in [results](results).

## The model

A four-layer network with 129,201 parameters: 28 inputs, hidden layers of 300, 300 and 100 with ReLU, and one output. It is trained with Adam (learning rate 0.001), binary cross-entropy loss and a batch size of 1,024.

## Run it

1. Build the image and push it to your registry: `docker build -t your-name/higgs-train .`
2. Put your image name in `k8s/train-gpu.yaml` and `k8s/train-cpu.yaml`.
3. Create the storage: `kubectl apply -n your-namespace -f k8s/storage.yaml`
4. Start the training: `kubectl apply -n your-namespace -f k8s/train-gpu.yaml`

The first run downloads the dataset, and later runs reuse it.

The results above came from an earlier image with the same Python code. The Docker and Kubernetes files here were simplified afterward and have not been rerun.
