const tf = require('@tensorflow/tfjs-node');
const https = require('https');
const fs = require('fs');

const MNIST_IMAGES_URL = 'https://storage.googleapis.com/learnjs-data/model-builder/mnist_images.png';
const MNIST_LABELS_URL = 'https://storage.googleapis.com/learnjs-data/model-builder/mnist_labels_uint8';

const IMAGE_SIZE = 784;
const NUM_CLASSES = 10;
const NUM_DATASET_ELEMENTS = 65000;
const NUM_TRAIN_ELEMENTS = 55000;

async function fetchFromUrl(url) {
  return new Promise((resolve, reject) => {
    https.get(url, (res) => {
      const data = [];
      res.on('data', (chunk) => data.push(chunk));
      res.on('end', () => resolve(Buffer.concat(data)));
    }).on('error', reject);
  });
}

// Node.js doesn't have HTML Image/Canvas to easily parse PNGs into ImageDatas.
// But we can use an external simple package to decode the png, or just fetch the raw data.
// A better way: Let's install 'canvas' package for node, which provides the missing Image and Canvas APIs!
