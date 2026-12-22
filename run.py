import os
import cv2
import numpy as np
import tensorflow as tf
import h5py

from tensorflow.keras.layers import Dense, Dropout, Flatten
from tensorflow.keras.models import Model
from tensorflow.keras.applications import VGG16


def VGG():

    num_classes = 10
    model = VGG16(weights='imagenet', include_top=False, input_shape=(32, 32, 3))

    #Adding custom Layers
    x = model.output
    x = Flatten()(x)
    x = Dense(256, activation="relu")(x)
    x = Dropout(0.5)(x)
    x = Dense(256, activation="relu")(x)
    predictions = Dense(num_classes, activation="softmax")(x)

    # creating the final model
    model = Model(inputs = model.input, outputs = predictions)
    return model


def pipeline(img, model, mina, maxa, thred, norm=False, blur=False):

    orig = img.copy()

    # MSER
    pos = []
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    if blur:
        gray = cv2.GaussianBlur(gray, (5,5), 0)
    mser = cv2.MSER_create(_min_area=mina, _max_area=maxa)
    regions, _ = mser.detectRegions(gray)

    for i, p in enumerate(regions):
        xmax, ymax = np.amax(p, axis=0)
        xmin, ymin = np.amin(p, axis=0)
        # if xmax - xmin > 2 and ymax - ymin > 2:
        pos.append((xmin, ymin, xmax, ymax))

    # NMS
    scores = [0.9] * len(pos)
    max_output_size = 15
    iou_threshold = 0.5
    # pos = np.array(pos)
    # if pos.shape == 2:
    selected_indices = tf.image.non_max_suppression(pos, scores, max_output_size, iou_threshold)
    selected_boxes = tf.gather(pos, selected_indices)

    # CNN Prediction
    img = img.astype('float')
    img /= 255.0
    if norm:
        m, std = np.mean(img), np.std(img)
        img = (img - m) / std
    prob = []
    for i in selected_indices:
        xmin, ymin, xmax, ymax = pos[i]
        cutout = img[ymin:ymax, xmin:xmax]
        cutout = cv2.resize(cutout, (32, 32))
        cutout = cutout.reshape(1, 32, 32, 3)
        result = model.predict(cutout)
        label = result.argmax()
        p = result.max()
        if p > thred:
            prob.append((label, p))
            cv2.rectangle(orig, (xmin, ymin), (xmax, ymax), (0, 255, 0), 2)
            cv2.putText(orig, str(label), (xmin, ymin), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2, cv2.LINE_AA)

    return orig, prob


if __name__ == "__main__":

    directory = 'graded_images'
    if not os.path.exists(directory):
        os.makedirs(directory)

    inputs = ['1.jpg', '2.jpg', '3.jpg', '4.jpg', '5.jpg']
    outputs = ['1.png', '2.png', '3.png', '4.png', '5.png']

    model = VGG()
    model.load_weights('model3_c10.hdf5')

    for image_in, image_out in zip(inputs, outputs):

        img = cv2.imread(image_in)
        out, prob = pipeline(img, model, 250, 1200, 0.9)

        filename = os.path.join(directory, image_out)
        cv2.imwrite(filename, out)

        # print(prob)
