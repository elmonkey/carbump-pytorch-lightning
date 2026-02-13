#!/usr/bin/env python
import os
import sys
import time
thispath = os.path.dirname(os.path.abspath(__file__))
import pickle
from copy import copy
import random
import numpy as np
import numpy.random as npr
import cv2
import torch
from torch.utils import data as torchdata
import torch.nn.functional as torchfun
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.utils_misc import describe, fstr, imshow, uint8clip, vnograd, halfpt, istorchtensor, np_softmax, np_reldif
from src.cython_utils import slightly_impute_enough_for_conv_of_size_3
import math 
import skimage

from pickledic_utils import read_pkl7_file  # checks that it has readable keys

np.set_printoptions(precision=2, linewidth=240, suppress=True)


def get_hdf5_files_in_folder(somefold, warn_if_less_than=None, extn='.pkl7'):
    assert os.path.isdir(somefold), somefold
    h5files = sorted([ff for ff in os.listdir(somefold) if ff.endswith(extn)])
    if warn_if_less_than is not None and len(h5files) <= warn_if_less_than:
        print("warning: folder \'"+somefold+"\' only has "+str(len(h5files))
              + " hdf5 data files (want >= "+str(warn_if_less_than)+")")
    #print(len(h5files))
    return h5files


colorsfile = os.path.join(thispath, '..', 'colors.npy')
assert os.path.isfile(colorsfile), colorsfile
palette = np.load(colorsfile, allow_pickle=False).reshape((-1, 1, 3))
palette = palette[1:, :, :]  # color offset
palette = np.split(np.float32(palette)/255., palette.shape[0])

MSCOCO_all_classes = ('__background__', 'person', 'bicycle', 'car', 'motorcycle', 'airplane', 'bus', 'train', 'truck', 'boat', 'traffic light', 'fire hydrant', 'stop sign', 'parking meter', 'bench', 'bird', 'cat', 'dog', 'horse', 'sheep', 'cow', 'elephant', 'bear', 'zebra', 'giraffe', 'backpack', 'umbrella', 'handbag', 'tie', 'suitcase', 'frisbee', 'skis', 'snowboard', 'sports ball', 'kite', 'baseball bat', 'baseball glove', 'skateboard', 'surfboard',
                      'tennis racket', 'bottle', 'wine glass', 'cup', 'fork', 'knife', 'spoon', 'bowl', 'banana', 'apple', 'sandwich', 'orange', 'broccoli', 'carrot', 'hot dog', 'pizza', 'donut', 'cake', 'chair', 'couch', 'potted plant', 'bed', 'dining table', 'toilet', 'tv', 'laptop', 'mouse', 'remote', 'keyboard', 'cell phone', 'microwave', 'oven', 'toaster', 'sink', 'refrigerator', 'book', 'clock', 'vase', 'scissors', 'teddy bear', 'hair drier', 'toothbrush',)

obj_reduc_selidxs = \
    [MSCOCO_all_classes.index('__background__'),
     MSCOCO_all_classes.index('person'),
     MSCOCO_all_classes.index('car'),
     MSCOCO_all_classes.index('motorcycle'),
     MSCOCO_all_classes.index('bus'),
     MSCOCO_all_classes.index('truck'),
     MSCOCO_all_classes.index('traffic light'),
     MSCOCO_all_classes.index('stop sign'),
     ]

invert_sel_idxs = {ii: MSCOCO_all_classes[obj_reduc_selidxs[ii]]
                   for ii in range(len(obj_reduc_selidxs))} # basically creates a dictionary of key:value as serial: mscoco index 


def build_classes_reduction(obj_selidxs__, invert_selidxs__):
    def obj_classes_reduction__(arr):
        assert isinstance(arr, np.ndarray), str(type(arr))
        if len(arr.shape) == 0:
            newar = np.zeros((81,), dtype=np.float32)
            newar[int(arr)] = 1.
            arr = np.copy(newar)
        assert len(arr.shape) == 1, str(arr.shape)
        ret = arr[np.int64(obj_selidxs__)]
        #assert list(ret.shape) == [7, ] and ret.dtype == arr.dtype, str(
        #    ret.shape)+', '+str(ret.dtype)+' vs '+str(arr.dtype)
        # modified, sudipta
        assert list(ret.shape) == [8, ] and ret.dtype == arr.dtype, str(
            ret.shape)+', '+str(ret.dtype)+' vs '+str(arr.dtype)
        return ret

    def reduced_index_invert_to_obj_class_name__(arr):
        assert isinstance(arr, np.ndarray), str(type(arr))
        assert len(arr.shape) == 1, str(arr.shape)
        return invert_selidxs__[int(np.argmax(arr))]
    return obj_classes_reduction__, reduced_index_invert_to_obj_class_name__


obj_classes_reduction, reduced_index_invert_to_obj_class_name \
    = build_classes_reduction(obj_reduc_selidxs, invert_sel_idxs)


def videos_in_subfolders(root_dir, window_width):
    assert os.path.isdir(root_dir), root_dir
    window_width = int(window_width)
    assert window_width >= 4, str(window_width)

    subfolders = sorted([os.path.join(root_dir, ff) for ff in os.listdir(root_dir) if
                         os.path.isdir(os.path.join(root_dir, ff)) and not ff.endswith('_OUTPUTDETS')])
    
    sssfolders = []
    for subfold in subfolders:
        sssfolders.extend(sorted([os.path.join(subfold, ff) for ff in os.listdir(subfold) if
                                  os.path.isdir(os.path.join(subfold, ff)
                                                ) and not ff.endswith('_OUTPUTDETS')
                                  and len(get_hdf5_files_in_folder(os.path.join(subfold, ff),
                                                                   warn_if_less_than=window_width)) >= window_width]))
    
    return sssfolders





# tlwh (absolute tl position, to be differenced between pairs (without being unary embedded -- skips first unary RNN))
nfeat_bbox_abs = 4
nfeat_bbox_vel = 5  # tlvelocity + wh + detection confidence
nfeat_class = 7    # VIRAT reduced classes (mappable to MSCOCO), see "obj_classes_reduction"
# sudipta
nfeat_class = 8

# nfeat_mcresnet  = 4096 # resnet-101: res4b22 feats (1024x2x2 == 4096) from faster-rcnn
# nfeat_skelpose  = 18*3 # each is (x,y,confidence)
nfeat_vehicpose = 8*3*2  # see orientation prediction project; *2 is because azimuth AND elevation

include_vehicle_pose = False



if include_vehicle_pose:
    nfeat_tuple = (nfeat_bbox_abs, nfeat_bbox_vel, nfeat_class, nfeat_vehicpose)
else:
    nfeat_tuple = (nfeat_bbox_abs, nfeat_bbox_vel, nfeat_class)
nfeat_ALL = int(sum(nfeat_tuple))



def flip_mirror_x(xx, imshape):
    assert isinstance(xx, np.ndarray), str(type(xx))
    xx = xx.copy()
    assert xx.dtype == np.float32 and len(xx.shape) == 3, str(xx.shape)
    assert int(xx.shape[2]) == nfeat_ALL, str(xx.shape)+' vs '+str(nfeat_ALL)
    assert len(imshape) in (2, 3), str(len(imshape))
    assert min((float(vv) for vv in imshape[:2])) > 9 and max(
        (float(vv) for vv in imshape)) < 9999, str(imshape)

    assert imshape[1] > imshape[0], str(imshape)  # wide aspect ratio (tv screen)

    xexist = np.copy(np.amax(np.fabs(xx), axis=2, keepdims=True) > 1e-9)

    xx[:, :, 0] = float(imshape[1]) - xx[:, :, 0]
    xx[:, :, 4] *= -1.
    xx *= xexist  # zero vectors should still be zero (not imshape[1]-0)
    return xx


# this is for experimenting with different mechanisms for comparing pairwise features for objects
# as the baseline, objects have 16-dimensional features (4 position, 4 velocity, 1 detection confidence, 7 classes)
# in any relational layer, such features can be subtracted: f(a,b) --> f(a-b)
# that differencing can be specialized in the very first pairwise comparison;
#     for example, we can zero out all differences except for position coordinates, which would force the network
#     to use only relative distances to detect car crashes (when cars are close: crash; when they are far enough: not crash)
# this helps when experimenting with ablation studies (stripping away features to compare with simpler baselines)
def feats_diff_first_layer_input(x1, x2):
    x1sz = tuple(int(vv) for vv in x1.size())
    assert x1.size() == x2.size(), str(x1.size())+' vs '+str(x2.size())
    assert len(x1sz) > 1 and x1sz[-1] == nfeat_ALL, str(x1sz)+', '+str(nfeat_ALL)

    assert len(x1sz) == 5 and x1sz[2] == x1sz[3], str(x1sz)

    plaindiff = (x1 - x2)
    dxy = plaindiff[:, :, :, :, :2].clone()
    plaindiff[:, :, :, :, 0] = torch.sqrt(plaindiff[:, :, :, :, 0]**2 + plaindiff[:, :, :, :, 1]**2)

    avgsize = 0.5*(torch.sqrt(x1[:, :, :, :, 0]**2 + x1[:, :, :, :, 1]**2)
                   + torch.sqrt(x2[:, :, :, :, 0]**2 + x2[:, :, :, :, 1]**2))

    plaindiff[:, :, :, :, 1] = plaindiff[:, :, :, :, 0] / \
        torchfun.threshold(avgsize, threshold=1e-7, value=1e-7)
    plaindiff[:, :, :, :, 0] = 0.   # yo...
    plaindiff[:, :, :, :, 2:] = 0.   # yo...

    return plaindiff

'''
feature:
centroid, change of shape, 8 directional velocity, 4 moment of inertia, size of box 
(2+2+8+4+2)= 18 +1  # also added confidence as the 19th feature 

# should i take change of velocity or the velocity?
# should i take just the moment or change of moment? 

# now taking the change 
'''
include_moment= True

nfeat_centroid=2
nfeat_shape_change=2
nfeat_velocity=8
nfeat_moment = 4 
nfeat_length = 2
nfeat_confidence = 1 #to check broken id 

include_vehicle_pose = False

if include_vehicle_pose:
    nfeat_tuple = (nfeat_centroid, nfeat_shape_change, nfeat_velocity, nfeat_moment, nfeat_length, nfeat_confidence, nfeat_vehicpose)
elif include_moment:
    nfeat_tuple = (nfeat_centroid, nfeat_shape_change, nfeat_velocity, nfeat_moment, nfeat_length, nfeat_confidence)
else:
    nfeat_tuple = (nfeat_centroid, nfeat_shape_change, nfeat_velocity, nfeat_length, nfeat_confidence)

nfeat_ALL = int(sum(nfeat_tuple))



class ActivityDetTimeSeries_1(torchdata.Dataset):  # this is for new architecture 
    def __init__(self, subfolds_with_pkls, window_width,
                 enable_fliplr= False, # setting it to false, initially True
                 enable_timereverse= False,
                 verbose_loading= False,
                 stratified_sampling=True,
                 MAXOBJS=8,
                 pad_obj_tensors_to_maxobjs=False, # it was set to true 
                 event_types_we_care_about_mapping=None):

        self.nfeat_ALL = int(nfeat_ALL)
        assert isinstance(subfolds_with_pkls, list) or isinstance(
            subfolds_with_pkls, tuple), str(type(subfolds_with_pkls))
        window_width = int(window_width)
        assert window_width >= 4 or window_width == -7, str(window_width)
        self.load_full_vids_without_trimming = False
        if window_width == -7:
            self.load_full_vids_without_trimming = True
            window_width = 1
        MAXOBJS = int(MAXOBJS)
        assert MAXOBJS >= 2 and MAXOBJS <= 1000, str(MAXOBJS)
        self.window_width = window_width
        self.enable_fliplr = bool(enable_fliplr)
        self.enable_timereverse = bool(enable_timereverse)
        self.pad_obj_tensors_to_maxobjs = bool(pad_obj_tensors_to_maxobjs)
        sssfolders = sorted(subfolds_with_pkls)
        for subfold in sssfolders:
            assert isinstance(subfold, str) and os.path.isdir(subfold), str(subfold)
            
            assert len(get_hdf5_files_in_folder(subfold, warn_if_less_than=window_width)
                       ) >= window_width, str(subfold)
        stratified_sampling = bool(stratified_sampling)
        num_h5_files = 0
        num_sampleable_windows = 0
        self.h5_files_by_sfold = {}
        self.h5_windows_by_sample_idx = []
        self.h5_windows_by_s_validity = []
        stratif_sampling_weights = []
        for ssfold in sssfolders:
            assert ssfold not in self.h5_files_by_sfold, ssfold + \
                ', '+str(self.h5_files_by_sfold.keys())
            self.h5_files_by_sfold[ssfold] = get_hdf5_files_in_folder(ssfold)
            numh5files = len(self.h5_files_by_sfold[ssfold])
            assert numh5files >= window_width, str(
                numh5files)+' vs '+str(window_width)+'\nin folder '+str(ssfold)+'\n'
            num_h5_files += numh5files
            if self.load_full_vids_without_trimming:
                num_sampleable_here = 1
            else:
                num_sampleable_here = (numh5files - window_width + 1)
            num_sampleable_windows += num_sampleable_here
            appendthese = []
            for ii in range(num_sampleable_here):
                appendthese.append((ssfold, ii))
            self.h5_windows_by_sample_idx.extend(appendthese)
            self.h5_windows_by_s_validity.extend([True for idx in range(num_sampleable_here)])
            if stratified_sampling:
                stratif_sampling_weights.extend(
                    [1./float(num_sampleable_here) for idx in range(num_sampleable_here)])

        if stratified_sampling:
            renormalization_sum = sum(stratif_sampling_weights)
            assert np.fabs(renormalization_sum - float(len(sssfolders))
                           ) < 1e-6, str(renormalization_sum)+' vs '+str(len(sssfolders))
            renormalization_sum = float(len(sssfolders))
            new_stratif_weights = np.float64(
                [ww/renormalization_sum for ww in stratif_sampling_weights])
            self.stratif_sampling_indices = np.searchsorted(
                #new_stratif_weights.cumsum(), npr.uniform(size=(num_sampleable_windows*200,)))
                new_stratif_weights.cumsum(), npr.uniform(size=(num_sampleable_windows * window_width,)))
            #describe("self.stratif_sampling_indices", self.stratif_sampling_indices)
        else:
            self.stratif_sampling_indices = list(range(len(self.h5_windows_by_sample_idx)))

        #print("found "+str(len(sssfolders))+" subfolders with "+str(num_h5_files) +
        #      " hdf5 files ("+str(num_sampleable_windows)+" sampleable windows)")
        assert len(self.h5_windows_by_sample_idx) == num_sampleable_windows, str(
            len(self.h5_windows_by_sample_idx))+' vs '+str(num_sampleable_windows)

        assert isinstance(event_types_we_care_about_mapping,
                          dict), 'please provide event type mapping (dictionary)'
        self.event_types_we_care_about_mapping = event_types_we_care_about_mapping
        uniqueevents = set([int(tup[1]) for tup in event_types_we_care_about_mapping.items()])
        self.neventtypes = len(uniqueevents)

        if self.load_full_vids_without_trimming:
            self.window_width = int(1e9)

        self.MAXOBJS = MAXOBJS
        self.files_with_vehicle_orients = set([])
        self.files_without_vehi_orients = set([])
        self.verbose_loading = bool(verbose_loading)

    def __len__(self):
        return len(self.stratif_sampling_indices)

    def __getitem__(self, stratidx, forceflip=None):
        while not self.h5_windows_by_s_validity[int(self.stratif_sampling_indices[stratidx])]:
            stratidx = random.choice(range(int(self.__len__())))
        sampledid = int(self.stratif_sampling_indices[stratidx])

        winbyidx = self.h5_windows_by_sample_idx[sampledid]
        h5files = self.h5_files_by_sfold[winbyidx[0]][winbyidx[1]:(winbyidx[1]+self.window_width)]
        if self.load_full_vids_without_trimming:
            assert len(h5files) > 0, str(len(h5files))
        else:
            assert len(h5files) == self.window_width, str(
                len(h5files))+' vs '+str(self.window_width)
        num_vid_frames = int(len(h5files))

        if self.enable_fliplr:
            isflipped = bool(int(npr.binomial(n=1, p=0.5)))  # flip L/R augmentation
        else:
            isflipped = False
        if forceflip is not None:
            assert isinstance(forceflip, bool), str(type(forceflip))
            isflipped = copy(forceflip)
            #print("######## SAMPLING ID "+str(sampledid)+" WITH FLIP MODE "+str(isflipped))

        if self.enable_timereverse:
            timereversed = bool(int(npr.binomial(n=1, p=0.5)))
        else:
            timereversed = False
        assert isinstance(winbyidx, tuple), str(type(winbyidx))
        assert len(winbyidx) == 2, str(len(winbyidx))
        winbyidx = (winbyidx[0], winbyidx[1], {'flip': isflipped, 'timerev': timereversed})

        all_objids_visible_or_not = set([])
        objid_to_visible_frames = {}
        feats_by_obj_id = {}
        events_by_objid = {}
        event_frames = {}

        for ii in range(len(h5files)):
            thish5file = os.path.join(winbyidx[0], h5files[ii])
            assert os.path.isfile(thish5file), thish5file
            pdata = read_pkl7_file(thish5file)
            assert isinstance(pdata, dict), str(type(pdata))
            assert 'obj_ids' in pdata, 'obj_ids'
            assert isinstance(pdata['obj_ids'], np.ndarray), str(type(pdata['obj_ids']))
            assert len(pdata['obj_ids'].shape) in [1, 2] and max(pdata['obj_ids'].shape) == pdata['obj_ids'].size \
                and pdata['obj_ids'].dtype == np.int64, str(pdata['obj_ids'].shape)+', '+str(pdata['obj_ids'].dtype)
            
            if type(pdata['frame_img_shape']).__module__==np.__name__:
                frame_img_shape1=tuple(pdata['frame_img_shape'])
                frame_img_shape=(int(frame_img_shape1[0]), int(frame_img_shape1[1]), int(frame_img_shape1[2]))
            else:
                frame_img_shape=pdata['frame_img_shape']
            
            assert isinstance(frame_img_shape, tuple), str(type(frame_img_shape))
            assert len(frame_img_shape) in (2, 3) and isinstance(frame_img_shape[0], int), str(
                len(frame_img_shape))+', '+str(type(frame_img_shape[0]))
            if len(frame_img_shape) == 3:
                assert frame_img_shape[2] == 3, str(frame_img_shape)
            assert len(pdata['obj_classes'].shape) in (1, 2), str(pdata['obj_classes'].shape)

            # TODO: EXTREMELY HACKY: FIX EITHER VIRAT OR ARTIFICIAL DATA
            if not frame_img_shape[1] > frame_img_shape[0]:
                frame_img_shape = (frame_img_shape[1], frame_img_shape[0])
            # TODO: EXTREMELY HACKY: FIX EITHER VIRAT OR ARTIFICIAL DATA

            assert frame_img_shape[1] > frame_img_shape[0], str(
                frame_img_shape)  # expect wide aspect ratio
            # frame_img_shape is format: (rows, cols)

            for jj in range(pdata['obj_ids'].size):
                obid = int(pdata['obj_ids'][jj])
                all_objids_visible_or_not.update([obid, ])

                thesefeat = np.zeros((nfeat_ALL,), dtype=np.float32)

                # note: expect bbox of format: (col0, row0, col1, row1)
                thisbbox = pdata['obj_bboxes'][jj].flatten().copy()
                if thisbbox.size == 4:  # from ground truth; set detection confidence to 1
                    thisbbox = np.concatenate((thisbbox, np.float32([1., ])), axis=0)

                # if object exists with nonzero confidence
                thisobexists = bool(float(thisbbox[4]) > 1e-5)
                if not thisobexists:
                    if self.verbose_loading:
                        print("object "+str(obid)+" not included because confidence " +
                              str(thisbbox[4])+" is too low")
                else:
                    if isflipped:
                        newleft = float(frame_img_shape[1]) - thisbbox[2]  # shape[1]-1 ?
                        thisbbox[2] = float(frame_img_shape[1]) - thisbbox[0]
                        thisbbox[0] = newleft
                    assert thisbbox[2] > thisbbox[0], str(thisbbox)

                    # if exists, it should have nonzero size
                    boxwidthheights = np.copy(thisbbox[2:4] - thisbbox[0:2])
                    assert np.amin(boxwidthheights) > 1.1, str(
                        boxwidthheights)  # expect object size to be > 1 pixel

                    bbcenter = thisbbox[:2] + 0.5*boxwidthheights
                    if np.amin(bbcenter) < 0. or bbcenter[0] > frame_img_shape[1] or bbcenter[1] > frame_img_shape[0]:
                        thisobexists = False
                        if self.verbose_loading:
                            print("object "+str(obid)+" not included because center " +
                                  str(bbcenter)+" is outside image boundaries "+str(frame_img_shape))
                    
                    #print(pdata['obj_classes'][jj, ...])


                    obclassreduced = obj_classes_reduction(pdata['obj_classes'][jj, ...])
                    box_info=thisbbox.copy()
                    #print(obclassreduced)

                    #sys.exit()


                    if np.argmax(obclassreduced) >= 9:
                        thisobexists = False  # we only care about cars, people, and trucks, for now!
                        if self.verbose_loading:
                            print("object "+str(obid)+" not included because its class " +
                                  str(obclassreduced)+" isnt interesting")

                    assert list(thisbbox.shape) == [5, ], str(thisbbox.shape)
                    if thisobexists:
                        # bbox format is (center-col, center-row, log-width, log-height)
                        '''
                        nfeat_centroid=2
                        nfeat_length = 2
                        nfeat_shape_change=2
                        nfeat_velocity=8
                        nfeat_moment = 4           
                        nfeat_confidence = 1              
                        '''
                        thisbbox[0:2] = bbcenter
                        thisbbox[2:4] = np.log(boxwidthheights)  # log scale for width & height


                        nft = 0
                        thesefeat[nft:(nft+nfeat_centroid)] = thisbbox[:2]
                        nft += nfeat_centroid

                        thesefeat[nft:(nft+nfeat_length)] = thisbbox[2:4]
                        nft += nfeat_length

                        thesefeat[nft:(nft+nfeat_shape_change)] = thisbbox[2:4]
                        nft += nfeat_shape_change 

                        # only giving the centroid info, calculate other directional measure later
                        thesefeat[nft:(nft+2)] = thisbbox[:2]  
                        nft += nfeat_velocity

                        
                        # adding moment as feature
                        if include_moment:
                            # get mask moment information
                            binary_mask = pdata['fcis_masks'][jj].copy()
                            contours, _ = cv2.findContours(binary_mask,cv2.RETR_TREE,cv2.CHAIN_APPROX_SIMPLE)
                            if len(contours)!=0:
                                contour = contours[0].astype(np.int8)
                                contour[:,:,0] += int(box_info[0])
                                contour[:,:,1] += int(box_info[1])
                                M2=skimage.measure.moments_coords_central(np.squeeze(contour,axis=1))
                                M=skimage.measure.moments_normalized(M2)
                                #moment_feature=np.array([M[0,0],M[0,1],M[1,0],M[1,1],M[2,0],M[0,2],M[2,1],M[1,2],M[3,0],M[0,3]],dtype=np.float32)
                                moment_feature=np.array([M[2,0],M[0,2],M[2,1],M[1,2]],dtype=np.float32)
                                
                                # to check how the moment is performing
                                #moment_feature=np.zeros(nfeat_moment,dtype=np.float32)
                                thesefeat[nft:(nft+nfeat_moment)]=moment_feature
                            nft += nfeat_moment

                        thesefeat[nft:(nft+nfeat_confidence)] = thisbbox[4]  
                        nft += nfeat_confidence



                            
                        assert np.amin(obclassreduced) > -0.00001 and np.amax(obclassreduced) < 1.00001, \
                            str(np.amin(obclassreduced))+", "+str(np.amax(obclassreduced))

                        # TODO: TODO: make use of isflipped
                        #assert 'obj_mcfeats' in pdata, str(winbyidx)
                        #thesefeat[nft:(nft+nfeat_mcresnet)] = pdata['obj_mcfeats'][jj,:]
                        #nft       +=       nfeat_mcresnet
                        # if 'obj_humpose' in pdata:
                        #    thesefeat[nft:(nft+nfeat_skelpose)] = pdata['obj_humpose'][jj,:]
                        #nft         +=         nfeat_skelpose

                        if include_vehicle_pose:
                            if 'obj_orients' in pdata:
                                orft = pdata['obj_orients'][jj, :]
                                assert nfeat_vehicpose % 2 == 0, str(nfeat_vehicpose)
                                #describe("orft before", orft)
                                nazim = int(nfeat_vehicpose//2)
                                orft[:nazim] = np_softmax(orft[:nazim])
                                orft[nazim:] = np_softmax(orft[nazim:])
                                #describe("orft after ", orft)
                                thesefeat[nft:(nft+nfeat_vehicpose)] = orft
                                self.files_with_vehicle_orients.update([sampledid, ])
                            else:
                                self.files_without_vehi_orients.update([sampledid, ])
                                fwith = float(len(self.files_with_vehicle_orients))
                                fwout = float(len(self.files_without_vehi_orients))
                                if fwout > 5. and random.randint(0, 50000) < 5:
                                    print("info: no obj orients in \'"+str(thish5file) +
                                          "\'; fraction without: "+str(fwout/(fwith+fwout)))

                if thisobexists:
                    if obid not in objid_to_visible_frames:
                        objid_to_visible_frames[obid] = set([ii, ])
                    else:
                        objid_to_visible_frames[obid].update([ii, ])

                if obid not in feats_by_obj_id:
                    feats_by_obj_id[obid] = np.zeros((num_vid_frames, nfeat_ALL), dtype=np.float32)
                feats_by_obj_id[obid][ii, :] = thesefeat
                if 'obj_events' in pdata and pdata['obj_events'][jj] is not None:
                    assert isinstance(pdata['obj_events'][jj], list), str(
                        type(pdata['obj_events'][jj]))
                    for eventinfo in pdata['obj_events'][jj]:
                        assert isinstance(eventinfo, dict), str(type(eventinfo))
                        assert 'event_id' in eventinfo, str([key for key in eventinfo])
                        assert 'event_type' in eventinfo, str([key for key in eventinfo])
                        assert 'other_objs' in eventinfo, str([key for key in eventinfo])
                        thiseventtype = int(eventinfo['event_type'])
                        if thiseventtype in self.event_types_we_care_about_mapping:
                            evid = int(eventinfo['event_id'])

                            # map event type to array index
                            thiseventtype = int(
                                self.event_types_we_care_about_mapping[thiseventtype])
                            assert thiseventtype >= 0 and thiseventtype < self.neventtypes, str(
                                thiseventtype)+', '+str(self.neventtypes)

                            if obid not in events_by_objid:
                                events_by_objid[obid] = [{} for ii in range(num_vid_frames)]

                            events_by_objid[obid][ii][evid] = (thiseventtype,
                                                               set([obid, ]+[int(othid) for othid in eventinfo['other_objs']]))
                            if evid not in event_frames:
                                #print("event id "+str(evid)+" involves object "+str(obid)+" and others "+str(events_by_objid[obid][ii][evid][1]))
                                event_frames[evid] = set([ii, ])
                            else:
                                event_frames[evid].update([ii, ])

        def valid_obj_features(featarr):
            assert isinstance(featarr, np.ndarray), str(type(featarr))
            assert len(featarr.shape) == 2 and list(featarr.shape) == [
                num_vid_frames, nfeat_ALL], str(featarr.shape)
            # max confidence; if less than 1%, object is invisible (invalid)
            # sudipta (new feature does not contain this)
            # but need to get rid of broken sample id
            if np.amax(featarr[:, nfeat_ALL-1]) < 0.01:   # last one is the confidence
                return False
            # else:
            return True

        simple_id_map = sorted(
            [int(key) for key in feats_by_obj_id if valid_obj_features(feats_by_obj_id[key])])
        id_to_key = {key: simple_id_map.index(key) for key in simple_id_map}

        if len(simple_id_map) <= 1:
            print("broken sampledid "+str(sampledid)+" -- "+str(len(simple_id_map)) +
                  " remaining valid objects -- returning another window")
            self.h5_windows_by_s_validity[sampledid] = False
            return self.__getitem__(stratidx)

        if self.verbose_loading:
            print("len(all_objids_visible_or_not) == "+str(len(all_objids_visible_or_not)))
            print("len(simple_id_map) (i.e. filtered by confidence and class) == "+str(len(simple_id_map)))

        # we just filtered valid objects by max confidence, filter other dicts keyed by objects too
        delthese = []
        for key in all_objids_visible_or_not:
            if key not in simple_id_map:
                delthese.append(key)
        for key in delthese:
            if key in objid_to_visible_frames:
                del objid_to_visible_frames[key]
            if key in events_by_objid:
                del events_by_objid[key]

        if self.verbose_loading:
            print("object id remapping (old,VIRAT --> new,pytorch):")
            for key in sorted([key for key in id_to_key]):
                print(str(key)+": "+str(id_to_key[key]))
            print("num objs "+str(len([key for key in events_by_objid]))
                  + ", num objs with events "+str(len([key for key in events_by_objid if max([len(kk) for kk in events_by_objid[key]]) > 0])))

            print("events:")
            for evid in event_frames:
                print("event "+str(evid)+" from " +
                      str(min(event_frames[evid]))+" to "+str(max(event_frames[evid])))
            print(" ")

        # build dense arrays
        all_feats_all_objs = np.zeros(
            (num_vid_frames, len(simple_id_map), nfeat_ALL), dtype=np.float32) # taking nfeat_ALL -1 to not take confidence score as feature
        for obid in id_to_key:
            all_feats_all_objs[:, id_to_key[obid], :] = feats_by_obj_id[obid]  # here not taking the last feature, confidence 
        del feats_by_obj_id  # free memory

        all_events_all_objs = np.zeros((num_vid_frames, len(simple_id_map), len(
            simple_id_map), self.neventtypes), dtype=np.float32)
        for obid, obev in events_by_objid.items():
            assert isinstance(obev, list), str(type(obev))
            assert len(obev) == num_vid_frames, str(len(obev))+' vs '+str(num_vid_frames)
            for ii in range(num_vid_frames):
                for evid, evtupdata in obev[ii].items():
                    eventtype = int(evtupdata[0])
                    assert eventtype >= 0 and eventtype < self.neventtypes, str(
                        eventtype)+', '+str(self.neventtypes)
                    assert isinstance(evtupdata[1], set), str(type(evtupdata[1]))

                    # -------------------------------------------------------------------------------
                    # unary car crashes (any car in a crash is itself crashing)

                    # sudipta
                    #let comment this out
                    
                    if obid in objid_to_visible_frames and ii in objid_to_visible_frames[obid]:
                        all_events_all_objs[ii, id_to_key[obid], id_to_key[obid], eventtype] = 1.

                    # pairwise activities (interactions)
                    for otherobid in evtupdata[1]:
                        assert isinstance(otherobid, int), str(type(otherobid))

                        evwarnstr = str(otherobid)+', '+str([key for key in id_to_key]) \
                            + '\nraw event type '+str(evtupdata[0])+', obj class '+str(np.argmax(all_feats_all_objs[ii, id_to_key[obid], :])) \
                            + ', frame '+str(h5files[ii])+', event id '+str(evid) \
                            + '\nobj ids in simple_id_map: '+str(simple_id_map)+'\n'
                        ##assert otherobid in id_to_key, evwarnstr

                        if otherobid in objid_to_visible_frames and ii in objid_to_visible_frames[otherobid] \
                                and obid in objid_to_visible_frames and ii in objid_to_visible_frames[obid]:
                            # object linkings for activity detection is symmetric and one-hot

                            if id_to_key[obid]!=id_to_key[otherobid]:
                                all_events_all_objs[ii, id_to_key[obid],
                                                id_to_key[otherobid], eventtype] = 1.
                                all_events_all_objs[ii, id_to_key[otherobid],
                                                id_to_key[obid], eventtype] = 1.

                            # -------------------------------------------------------------------------------
                            # unary car crashes (any car in a crash is itself crashing)
                            all_events_all_objs[ii, id_to_key[otherobid],
                                                id_to_key[otherobid], eventtype] = 1.
                            # -------------------------------------------------------------------------------

                        # else:
                        #    #evwarnings.append(evwarnstr)
                        #    #print(evwarnstr)

        ##describe("all_events_all_objs", all_events_all_objs)
        ##eventsperobj = np.sum(np.int64(np.round(all_events_all_objs)), axis=3)
        ##assert len(eventsperobj.shape) == 3 and eventsperobj.shape[1] == eventsperobj.shape[2], str(eventsperobj.shape)
        # assert np.amax(eventsperobj) in [0,1], str(winbyidx)+'\n'+str(np.amax(eventsperobj)) # one event per object per frame
        # if np.amax(eventsperobj) > 1:
        # print("TODO: resolve multiple simultaneous activities for an object" \
        # +" (e.g. person getting into car and loading objects into car at the same time) -- "+str(winidx))

        objswithsomething = np.amax(all_events_all_objs, axis=(0, 1, 3))
        #describe("objswithsomething", objswithsomething)
        # nothing happens (object does not correspond to any events)
        owh_nothing, = np.where(objswithsomething < 0.1)
        owh_somethg, = np.where(objswithsomething > 0.9)  # object corresponds to at least one event
        owh_nothing = list(owh_nothing)
        owh_somethg = list(owh_somethg)

        assert len(owh_nothing) + len(owh_somethg) == objswithsomething.size, \
            str(len(owh_nothing))+", "+str(len(owh_somethg))+", "+str(objswithsomething.size)

        while len(owh_nothing) + len(owh_somethg) > self.MAXOBJS:
            if len(owh_nothing) < len(owh_somethg):
                del owh_somethg[random.choice(range(len(owh_somethg)))]
            else:
                del owh_nothing[random.choice(range(len(owh_nothing)))]

        objs_kept = np.int64(owh_nothing + owh_somethg)
        assert len(objs_kept) <= self.MAXOBJS, str(len(objs_kept))

        # ---------------------
        # subsample based on selected objects (nothing will have been removed if len was < MAXOBJS)
        all_feats_all_objs = all_feats_all_objs[:, objs_kept, :]
        all_events_all_objs = all_events_all_objs[:, :, objs_kept, :]
        all_events_all_objs = all_events_all_objs[:, objs_kept, :, :]

        
        vv = nfeat_bbox_abs  # index offset
        all_feats_all_objs = slightly_impute_enough_for_conv_of_size_3(    
            np.float32(all_feats_all_objs), nfeat_ALL-1, 1e-5)  # checking the threshold of the confidence of the object
        # so making it check the last element instead of 9th element

        # need to calculate all directional velocity 

        '''
        nfeat_centroid=2
        nfeat_length = 2
        nfeat_shape_change=2
        nfeat_velocity=8
        nfeat_moment = 4           
        nfeat_confidence = 1              
        '''

        # not taking the difference of moment 
        vv_start = nfeat_centroid + nfeat_length
        vv_end = vv_start + nfeat_shape_change + 2 # 2 correspond to x and y velocity 

        bboxdiff = np.diff(all_feats_all_objs[:, :, vv_start:vv_end], axis=0)
        
        all_feats_all_objs[:, :, vv_start:vv_end] = 0.
        # smoothed (filtered with [0.5,0.5] temporal low pass filter)
        all_feats_all_objs[1:, :, vv_start:vv_end] += 0.5*bboxdiff
        all_feats_all_objs[:-1, :, vv_start:vv_end] += 0.5*bboxdiff
        # if confidence is nearly zero, set the whole feature vector to zero
        all_feats_all_objs *= np.float32(all_feats_all_objs[:, :, nfeat_ALL-1:nfeat_ALL] >= 1e-5)

        # now calculate other directional velocity  # 6 directional
        vel_start = nfeat_centroid + nfeat_length + nfeat_shape_change

        direc_vel = np.zeros((all_feats_all_objs.shape[0],all_feats_all_objs.shape[1],6), dtype=np.float32)
        direc_vel[:,:,:2] = -(all_feats_all_objs[:,:,vel_start: vel_start+2])
        direc_vel[:,:,2] =  (all_feats_all_objs[:,:,vel_start]+ all_feats_all_objs[:,:,vel_start+1])/math.sqrt(2)
        direc_vel[:,:,3] = - direc_vel[:,:,2]
        direc_vel[:,:,4] = (all_feats_all_objs[:,:,vel_start]- all_feats_all_objs[:,:,vel_start+1])/math.sqrt(2)
        direc_vel[:,:,5] = - direc_vel[:,:,4]
        all_feats_all_objs[:,:,vel_start+2:vel_start+nfeat_velocity]= direc_vel 


        # TEMPORAL FLIPPING (BE VERY CAREFUL -- PERSON GETTING INTO, AND OUT OF, CAR SHOULD BE THE SAME)
        if timereversed:
            all_feats_all_objs = np.copy(all_feats_all_objs[::-1, :, :])  # shape: (time, obj, feat)
            # shape: (time, obj, obj, events1hot)
            all_events_all_objs = np.copy(all_events_all_objs[::-1, :, :, :])

        # -------------------
        # CHECK SHAPES
        assert len(all_feats_all_objs.shape) == 3, str(all_feats_all_objs.shape)
        assert len(all_events_all_objs.shape) == 4, str(all_events_all_objs.shape)
        assert all_feats_all_objs.shape[1] == all_events_all_objs.shape[1], \
            str(all_feats_all_objs.shape)+' vs '+str(all_events_all_objs.shape)
        assert all_events_all_objs.shape[1] == all_events_all_objs.shape[2], \
            str(all_events_all_objs.shape)+' vs '+str(all_events_all_objs.shape)



        # -------------------
        # ZERO PAD AND ASSIGN WEIGHTS IF LESS THAN MAXOBJS
        all_mask_weights = None
        if self.pad_obj_tensors_to_maxobjs:
            psz = int(self.MAXOBJS) - int(all_feats_all_objs.shape[1])
            if psz > 0:
                all_mask_weights = np.ones((self.MAXOBJS,), dtype=np.float32)
                padtup = (psz//2, psz-(psz//2))
                all_feats_all_objs = np.pad(all_feats_all_objs, ((
                    0, 0), padtup,       (0, 0)), mode='constant')
                all_events_all_objs = np.pad(all_events_all_objs, ((
                    0, 0), padtup, padtup, (0, 0)), mode='constant')
                all_mask_weights[-psz:] = 0.
            else:
                all_mask_weights = np.ones((all_feats_all_objs.shape[1],), dtype=np.float32)

            # -------------------
            # CHECK SHAPES AGAIN
            assert len(all_feats_all_objs.shape) == 3, str(all_feats_all_objs.shape)
            assert len(all_events_all_objs.shape) == 4, str(all_events_all_objs.shape)
            assert all_feats_all_objs.shape[1] == all_events_all_objs.shape[1], \
                str(all_feats_all_objs.shape)+' vs '+str(all_events_all_objs.shape)
            assert all_events_all_objs.shape[1] == all_events_all_objs.shape[2], \
                str(all_events_all_objs.shape)+' vs '+str(all_events_all_objs.shape)
        
        return all_feats_all_objs, all_events_all_objs, all_mask_weights, winbyidx


def mycollate(batch):
    assert len(batch) >= 1, str(len(batch))
    neach = len(batch[0])
    # see return value of "ActivityDetTimeSeries.__getitem__()" above: xx,yy,ww,_
    assert neach == 4, str(neach)
    all_maskweights_None = []
    for bbb in batch:
        assert len(bbb) == neach, str(len(bbb))+' vs '+str(neach)+'\n'+str(bbb)
        all_maskweights_None.append(bbb[2] is None)
    if any(all_maskweights_None):
        assert all(all_maskweights_None)
        all_maskweights_None = True
    else:
        all_maskweights_None = False

    if all_maskweights_None:
        returnme = []
        for ii in range(len(batch)):
            assert len(batch[ii]) == neach, str(ii)+', '+str(len(batch[ii]))+' vs '+str(neach)
            returnme.append(tuple([(None if batch[ii][jj] is None else torch.from_numpy(
                batch[ii][jj][None, ...])) for jj in range(3)] + [batch[ii][3], ]))
        assert collated_type_dynamictensors(returnme) and not collated_type_densetensors(returnme)
        return returnme

    xxx = torch.stack(list((torch.from_numpy(bbb[0]) for bbb in batch)))
    yyy = torch.stack(list((torch.from_numpy(bbb[1]) for bbb in batch)))
    www = torch.stack(list((torch.from_numpy(bbb[2]) for bbb in batch)))
    meta = list((bbb[2] for bbb in batch))
    assert istorchtensor(xxx) and istorchtensor(yyy) and istorchtensor(www)
    returnme = (xxx, yyy, www, meta)
    assert collated_type_densetensors(returnme) and not collated_type_dynamictensors(returnme)
    return returnme


def collated_type_densetensors(checkme, expect_numpy=False):
    expect_numpy = bool(expect_numpy)
    if expect_numpy:
        def checktensor(xx): return isinstance(xx, np.ndarray) and xx.dtype in (
            np.float32, np.float64, np.int32, np.int64)
    else:
        checktensor = istorchtensor
    return (isinstance(checkme, tuple) or isinstance(checkme, list)) \
        and len(checkme) == 4 \
        and checktensor(checkme[0]) and checktensor(checkme[1]) \
        and (checktensor(checkme[2]) or checkme[2] is None) \
        and (isinstance(checkme[3], list) or isinstance(checkme[3], tuple))


def collated_type_dynamictensors(checkme):
    ret = isinstance(checkme, list) and len(checkme) >= 1
    if ret:
        for checkthis in checkme:
            ret = ret and collated_type_densetensors(checkthis)
    return ret


