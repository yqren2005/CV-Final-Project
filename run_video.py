import cv2
from run import *


def video_frame_generator(filename):

    video = cv2.VideoCapture(filename)
    while video.isOpened():
        ret, frame = video.read()
        if ret:
            yield frame
        else:
            break
    video.release()
    yield None


def mp4_video_writer(filename, frame_size, fps=18):

    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    return cv2.VideoWriter(filename, fourcc, fps, frame_size)


def run_video(filein, fileout, model, mina, maxa, thred, norm=False):

    image_gen = video_frame_generator(filein)
    new_image = image_gen.__next__()

    h, w, _ = new_image.shape
    video_out = mp4_video_writer(fileout, (w, h))
    count = 1

    while new_image is not None:
        img_out, _ = pipeline(new_image, model, mina, maxa, thred, norm)
        video_out.write(img_out)
        if count % 20 == 0:
            print('Processed %d images' %(count))
        new_image = image_gen.__next__()
        count += 1
    video_out.release()


if __name__ == "__main__":

    model = VGG()
    model.load_weights('model3_c10.hdf5')

    run_video('input.mp4', 'result.mp4', model, 1000, 5000, 0.7, norm=True)
