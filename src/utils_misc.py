import os
import sys
import time
import re
import numpy as np
import cv2
import torch
from torch.autograd import Variable


def tocuda(arr):
    if isinstance(arr, np.ndarray):
        arr = torch.from_numpy(arr)
    if torch.cuda.is_available():
        return arr.cuda()  # device=DEVID) # commented because pytorch now (>=0.3.0) respects CUDA_VISIBLE_DEVICES
    return arr


def get_num_gpus_avail():
    gpus_avail = []
    if os.environ.get('CUDA_VISIBLE_DEVICES'):
        gpus_avail_maybe = re.sub(r'[^0-9,]', '', os.environ.get('CUDA_VISIBLE_DEVICES')).split(',')
        for gpustr in gpus_avail_maybe:
            try:
                thisgpu = int(gpustr)
            except ValueError:
                continue
            gpus_avail.append(thisgpu)
    return gpus_avail


def vvol(arr):
    return Variable(tocuda(arr), volatile=True)


def vnograd(arr):
    return Variable(tocuda(arr), requires_grad=False)


def istorchtensor(arr):
    return isinstance(arr, torch.Tensor) \
        or isinstance(arr, torch.DoubleTensor) \
        or isinstance(arr, torch.LongTensor) \
        or isinstance(arr, torch.IntTensor)


class nextgetter:
    def __init__(self, obj_to_be_iterated, name=''):
        self.obj_to_be_iterated = obj_to_be_iterated
        self.curr_iter = iter(self.obj_to_be_iterated)
        self.steps = 0
        self.name = name

    def getnext(self, break_on_stop_iter=False):
        self.steps += 1
        retbatch = None
        try:
            retbatch = next(self.curr_iter)
        except StopIteration:
            if break_on_stop_iter:
                return None
        if retbatch is None:
            self.curr_iter = iter(self.obj_to_be_iterated)
            retbatch = next(self.curr_iter)
        assert retbatch is not None, str(self.name)+': '+str(self.steps)
        return retbatch


def fstr(value):
    return str(round(float(value), 4))


def itup(somelist):
    return tuple(int(vv) for vv in list(somelist))


def describe(name, arr, quiet=False):
    prstr = name
    if isinstance(arr, np.ndarray):
        prstr += ": shape "+str(arr.shape)+", dtype "+str(arr.dtype) + \
            "; min,max ("+str(np.amin(arr))+", "+str(np.amax(arr)) + \
            "); mean,std ("+str(np.mean(arr))+", "+str(np.std(arr)) + \
            "); median "+str(np.median(arr))
    else:
        prstr += ": type "+str(type(arr))
    if hasattr(arr, 'size') and callable(arr.size):  # pytorch array
        sizestr = [int(aa) for aa in arr.size()]
        prstr += ", size "+str(sizestr)
        try:
            prstr += ", type "+str(arr.type())
        except TypeError:  # https://discuss.pytorch.org/t/print-tensor-type/3696/5
            prstr += ", type "+str(arr.data.type())
    if not isinstance(arr, np.ndarray) or arr.dtype == np.object:
        try:  # lists, dictionaries, etc
            prstr += ", len "+str(len(arr))
            if len(arr) <= 4:
                for ii in range(len(arr)):
                    prstr += "\n        type(arr["+str(ii)+"] == "+str(type(arr[ii]))
        except TypeError:
            pass
    if not quiet:
        print(prstr)
    return prstr


def assert_list_of_valid_folders_or_files(thelist, specifically_folders=None):
    assert isinstance(thelist, list) and len(thelist) >= 1, str(thelist)
    for ff in thelist:
        assert os.path.exists(ff), ff
        if isinstance(specifically_folders, bool):
            if specifically_folders:
                assert os.path.isdir(ff), ff
            else:
                assert os.path.isfile(ff), ff


def is_image_extn(fname):
    ff = fname.lower()
    return ff[-4:] in ['.png', '.tif', '.jpg', '.bmp', '.pgm', '.ppm'] \
        or ff[-5:] in ['.tiff', '.jpeg']


def halfx(x1, x2):
    return int(round(0.5*(float(x1)+float(x2))))


def halfpt(p1, p2):
    assert len(p1) == len(p2), str(len(p1))+' vs '+str(len(p2))
    return tuple([halfx(p1[ii], p2[ii]) for ii in range(len(p1))])


def uint8clip(im):
    assert im.dtype in [np.float32, np.float64], str(im.dtype)
    #assert np.amax(im) <  1.0001, str(np.amax(im))
    #assert np.amin(im) > -0.0001, str(np.amin(im))
    return np.uint8(np.round(np.clip(im, -0.1, 255.1)))


def uint8norm(im):
    assert im.dtype in [np.float32, np.float64], str(im.dtype)
    amin = np.amin(im)
    return np.uint8(np.round(np.clip((im-amin)/(np.amax(im)-amin+1e-18), 0., 1.)*255.))


def np_reldif(xx, yy):
    return np.fabs(xx-yy) / (0.5 * np.maximum(1e-9, np.fabs(xx)+np.fabs(yy)))


def np_softmax(xx, axis=-1):
    assert isinstance(xx, np.ndarray), str(type(xx))
    if len(xx.shape) == 1:
        e_x = np.exp(xx - np.amax(xx))
        return e_x / np.sum(e_x)
    assert len(xx.shape) > 1, str(xx.shape)
    e_x = np.exp(xx - np.amax(xx, axis=axis, keepdims=True))
    return e_x / np.sum(e_x, axis=axis, keepdims=True)


def imshow(wname, arr):
    assert isinstance(arr, np.ndarray), str(type(arr))
    assert len(arr.shape) in [2, 3] and min(arr.shape) >= 3, str(arr.shape)
    if len(arr.shape) == 3:
        assert arr.shape[2] == 3, str(arr.shape)
    fsc = min(900./arr.shape[0], 1600./arr.shape[1])
    if fsc < 1.:
        cv2.imshow(wname, cv2.resize(arr, (0, 0), fx=fsc, fy=fsc, interpolation=cv2.INTER_AREA))
    else:
        cv2.imshow(wname, arr)


if __name__ == '__main__':
    from copy import copy
    import numpy.random as npr
    import torch.nn.functional as torchfun

    failmsgs = 0
    for ii in range(20):
        for shap in [(4,), (3, 4), (4, 3)]:
            test1 = npr.randn(*shap).astype(np.float32)
            assert list(test1.shape) == list(shap), str(test1.shape)+' vs '+str(shap)
            NPV = np_softmax(copy(test1))
            THV = torchfun.softmax(vnograd(copy(test1)), dim=-1).data.cpu().numpy()
            try:
                assert float(np.sum(np.fabs(NPV-THV))) < 1e-6, '\n' + \
                    str(test1)+'\n'+str(NPV)+'\n'+str(THV)
            except AssertionError as eee:
                print(str(eee))
                quit()
                failmsgs += 1
                assert failmsgs <= 1, str(eee)
    print("ok: tests passed")
