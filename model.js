/* ============================================================
   model.js — TensorFlow.js CNN for MNIST Digit Recognition
   ============================================================ */

const NeuroModel = (() => {
  const MODEL_SAVE_KEY = 'indexeddb://neurosketch-cnn';
  const MNIST_IMAGES_URL = 'https://storage.googleapis.com/learnjs-data/model-builder/mnist_images.png';
  const MNIST_LABELS_URL = 'https://storage.googleapis.com/learnjs-data/model-builder/mnist_labels_uint8';

  const IMAGE_SIZE = 784;   // 28 * 28
  const NUM_CLASSES = 10;
  const NUM_DATASET_ELEMENTS = 65000;
  const NUM_TRAIN_ELEMENTS = 55000;
  const NUM_TEST_ELEMENTS = NUM_DATASET_ELEMENTS - NUM_TRAIN_ELEMENTS;

  let model = null;
  let isTraining = false;

  // ---- Build CNN ----
  function buildModel() {
    const m = tf.sequential();

    m.add(tf.layers.conv2d({
      inputShape: [28, 28, 1],
      filters: 32,
      kernelSize: 3,
      activation: 'relu',
      kernelInitializer: 'heNormal'
    }));

    m.add(tf.layers.conv2d({
      filters: 64,
      kernelSize: 3,
      activation: 'relu',
      kernelInitializer: 'heNormal'
    }));

    m.add(tf.layers.maxPooling2d({ poolSize: 2 }));
    m.add(tf.layers.dropout({ rate: 0.25 }));
    m.add(tf.layers.flatten());

    m.add(tf.layers.dense({
      units: 128,
      activation: 'relu',
      kernelInitializer: 'heNormal'
    }));

    m.add(tf.layers.dropout({ rate: 0.5 }));

    m.add(tf.layers.dense({
      units: NUM_CLASSES,
      activation: 'softmax'
    }));

    m.compile({
      optimizer: tf.train.adam(0.001),
      loss: 'categoricalCrossentropy',
      metrics: ['accuracy']
    });

    return m;
  }

  // ---- Load MNIST Data ----
  async function loadMnistData(onProgress) {
    onProgress && onProgress('Downloading MNIST images...');

    // Load images
    const imgResponse = await fetch(MNIST_IMAGES_URL);
    const imgBuffer = await imgResponse.arrayBuffer();

    onProgress && onProgress('Processing images...');

    const img = new Image();
    const imgBlob = new Blob([imgBuffer]);
    const imgUrl = URL.createObjectURL(imgBlob);

    const imgData = await new Promise((resolve, reject) => {
      img.onload = () => {
        const canvas = document.createElement('canvas');
        canvas.width = img.width;
        canvas.height = img.height;
        const ctx = canvas.getContext('2d');
        ctx.drawImage(img, 0, 0);
        const data = ctx.getImageData(0, 0, canvas.width, canvas.height);
        URL.revokeObjectURL(imgUrl);
        resolve(data);
      };
      img.onerror = reject;
      img.src = imgUrl;
    });

    // Extract grayscale values
    const datasetImages = new Float32Array(NUM_DATASET_ELEMENTS * IMAGE_SIZE);
    for (let i = 0; i < NUM_DATASET_ELEMENTS * IMAGE_SIZE; i++) {
      datasetImages[i] = imgData.data[i * 4] / 255.0;
    }

    onProgress && onProgress('Downloading labels...');

    // Load labels
    const labelsResponse = await fetch(MNIST_LABELS_URL);
    const labelsBuffer = await labelsResponse.arrayBuffer();
    const datasetLabels = new Uint8Array(labelsBuffer);

    return { datasetImages, datasetLabels };
  }

  // ---- Train ----
  async function train(onProgress, onEpochEnd) {
    if (isTraining) return;
    isTraining = true;

    try {
      // Ensure a backend is ready (prefer WebGL, fall back to CPU)
      onProgress && onProgress('Initializing backend...');
      try {
        await tf.setBackend('webgl');
        await tf.ready();
      } catch (e) {
        console.warn('WebGL unavailable, using CPU backend:', e.message);
        await tf.setBackend('cpu');
        await tf.ready();
      }
      onProgress && onProgress('Building model (' + tf.getBackend() + ')...');
      model = buildModel();

      const { datasetImages, datasetLabels } = await loadMnistData(onProgress);

      onProgress && onProgress('Preparing training data...');

      // Create training tensors
      const trainImages = tf.tensor4d(
        datasetImages.slice(0, NUM_TRAIN_ELEMENTS * IMAGE_SIZE),
        [NUM_TRAIN_ELEMENTS, 28, 28, 1]
      );

      const trainLabels = tf.oneHot(
        tf.tensor1d(
          Array.from(datasetLabels.slice(0, NUM_TRAIN_ELEMENTS)),
          'int32'
        ),
        NUM_CLASSES
      );

      onProgress && onProgress('Training neural network...');

      const BATCH_SIZE = 512;
      const EPOCHS = 8;

      await model.fit(trainImages, trainLabels, {
        batchSize: BATCH_SIZE,
        epochs: EPOCHS,
        shuffle: true,
        validationSplit: 0.1,
        callbacks: {
          onEpochEnd: (epoch, logs) => {
            const pct = Math.round(((epoch + 1) / EPOCHS) * 100);
            onEpochEnd && onEpochEnd(epoch + 1, EPOCHS, logs, pct);
          }
        }
      });

      // Clean up tensors
      trainImages.dispose();
      trainLabels.dispose();

      // Save model
      await model.save(MODEL_SAVE_KEY);
      onProgress && onProgress('Model trained and saved!');

    } finally {
      isTraining = false;
    }
  }

  // ---- Load Pre-trained Model ----
  async function tryLoadSaved(onProgress) {
    try {
      onProgress && onProgress('Loading instantly...');
      model = await tf.loadLayersModel('./web_model/model.json');
      model.compile({
        optimizer: tf.train.adam(0.001),
        loss: 'categoricalCrossentropy',
        metrics: ['accuracy']
      });
      return true;
    } catch (e) {
      console.error('Failed to load pre-trained model:', e);
      return false;
    }
  }

  // ---- Predict ----
  function predict(imageData28x28) {
    if (!model) return null;

    return tf.tidy(() => {
      let tensor = tf.browser.fromPixels(imageData28x28, 1);
      tensor = tensor.toFloat().div(255.0);
      tensor = tensor.reshape([1, 28, 28, 1]);

      const prediction = model.predict(tensor);
      const probabilities = prediction.dataSync();

      // Get ranked results
      const results = Array.from(probabilities)
        .map((prob, idx) => ({ digit: idx, confidence: prob }))
        .sort((a, b) => b.confidence - a.confidence);

      return results;
    });
  }

  // ---- Public API ----
  return {
    train,
    tryLoadSaved,
    predict,
    isReady: () => model !== null,
    isTraining: () => isTraining
  };
})();
