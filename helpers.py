import numpy as np
from scipy.ndimage.morphology import grey_erosion, grey_dilation

def get_relaxed_x_to_y(xx, yy, relaxed_win=None):
    assert isinstance(xx, np.ndarray), str(type(xx))
    assert isinstance(yy, np.ndarray), str(type(yy))
    assert xx.shape == yy.shape, str(xx.shape)+' vs '+str(yy.shape)
    ysize = tuple(int(ii) for ii in yy.shape)
    assert len(ysize) == 5, '(batch, timelength, nobjs, nobjs, 1)'
    assert ysize[-1] == 1, str(ysize)
    xx = xx.copy()
    yy = yy.copy()
    if relaxed_win:
        yresh = yy.reshape((ysize[0], ysize[1], ysize[2]*ysize[3]*ysize[4])
                           ).transpose((1, 0, 2)).reshape((ysize[1], -1))
        xresh = xx.reshape((ysize[0], ysize[1], ysize[2]*ysize[3]*ysize[4])
                           ).transpose((1, 0, 2)).reshape((ysize[1], -1))
        xmax = grey_dilation(xresh, footprint=np.ones((relaxed_win, 1)), mode='constant')
        xmin = grey_erosion(xresh, footprint=np.ones((relaxed_win, 1)), mode='constant')
        xresh = (xmax*yresh) + (xmin*(1.-yresh))
        xx = xresh.reshape((ysize[1], ysize[0], ysize[2]*ysize[3]*ysize[4])
                           ).transpose((1, 0, 2)).reshape(ysize)
    return xx