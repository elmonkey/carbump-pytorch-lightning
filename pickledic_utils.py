import os,sys
import pickle
import numpy as np
from copy import copy

import logging
import coloredlogs

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)
coloredlogs.install(level='DEBUG', logger=logger)


def halfx(x1, x2):
    return int(round(  0.5*(float(x1)+float(x2))  ))
def halfpt(p1, p2):
    assert len(p1) == len(p2), str(len(p1))+' vs '+str(len(p2))
    return tuple([halfx(p1[ii],p2[ii]) for ii in range(len(p1))])


def clip_bbox_to_img_bounds(bbox, img_shape, rightminus1=False):
    assert len(img_shape) in [2,3], str(img_shape)
    if not isinstance(bbox,list):
        assert isinstance(bbox,tuple), str(type(bbox))
        bbox = list(bbox)
    rightoffset = 0
    if bool(rightminus1):
        rightoffset = 1
    for ii in range(4):
        bbox[ii] = max(0, min(bbox[ii], max(0,img_shape[(ii+1)%2]-rightoffset)))
    return bbox


def __check_same_length_as_numids(pdic, num_ids, some_key):
    assert isinstance(pdic,dict),   str(type(pdic))
    assert isinstance(num_ids,int), str(type(num_ids))
    assert isinstance(some_key,str),str(type(some_key))


    if some_key in pdic:
        # can only be a numpy array or a list
        #print(num_ids)
        #print(some_key)
        #print(pdic[some_key])
        if isinstance(pdic[some_key], np.ndarray):
            assert int(pdic[some_key].shape[0]) == num_ids, str(pdic[some_key].shape)+' vs '+str(num_ids)
        else:
            assert isinstance(pdic[some_key], list), str(type(pdic[some_key]))
            assert len(pdic[some_key]) == num_ids, str(len(pdic[some_key]))+' vs '+str(num_ids)


# see also: https://docs.google.com/document/d/1LkUHpPy9WyPs_d8A7ooweONo0d5mjV4cobdeWmbTp4E/edit?usp=sharing
lightweight_cacheable_pkl7_keys = set([
                      'obj_ids',    # array shape [nobjs,] or [nobjs,1]
                      'obj_classes',# array shape [nobjs,] or [nobjs,1] means must be integer index; else one-hot [nobjs,nclasses]
                      'obj_bboxes', # array shape [nobjs, 4 or 5]; if 5 then 5th element is confidence (else assumed 1)
                      'obj_events', # obj_events is ok if it's None or an empty list
                      'fcis_dets',  # list of: (objclass, detscore, bbox, maskshape, trackidx)
                      'fcis_masks',

                      'frame_img_shape',
                      'frame_num',
                    ])

listlike_pkl7_keys = set(['obj_ids',
                      'obj_classes',
                      'obj_bboxes',
                      'obj_events', # obj_events is ok if it's None or an empty list
                      'obj_mcfeats',
                      'obj_humpose',
                      'obj_orients',
                      'fcis_dets',
                      'fcis_masks',
                     ])
def assert_pickledic_has_minimal_keys(pdic, name=''):
    assert isinstance(pdic, dict), str(type(pdic))
    # these keys are required
    assert 'obj_ids'         in pdic.keys(), str(pdic.keys())+'\n'+str(name)
    assert 'obj_classes'     in pdic.keys(), str(pdic.keys())+'\n'+str(name)
    assert 'obj_bboxes'      in pdic.keys(), str(pdic.keys())+'\n'+str(name)
    assert 'frame_img_shape' in pdic.keys(), str(pdic.keys())+'\n'+str(name)
    # check aspects of those, and other optional keys
    assert pdic['obj_ids'].shape[0] == pdic['obj_ids'].size, \
        str(pdic['obj_ids'].shape)+' vs '+str(pdic['obj_ids'].size)+'\n'+str(name)
    if pdic.get('obj_events') is not None:
        assert isinstance(pdic['obj_events'],list), str(type(pdic['obj_events']))+'\n'+str(name)
        if len(pdic['obj_events']) > 0:
            for ii in range(len(pdic['obj_events'])):
                assert isinstance(pdic['obj_events'][ii], list), \
                    str(ii)+', '+str(type(pdic['obj_events'][ii]))+'\n'+str(pdic['obj_events'][ii])
                for jj in range(len(pdic['obj_events'][ii])):
                    assert isinstance(pdic['obj_events'][ii][jj], dict), \
                        str(ii)+', '+str(jj)+', '+str(type(pdic['obj_events'][ii][jj])) \
                        +'\n'+str(pdic['obj_events'][ii][jj])
    if pdic['obj_ids'].size == 0:
        return
    num_ids = int(pdic['obj_ids'].shape[0])
    assert num_ids >= 1, 'we just checked that it has nonzero size; '+str(num_ids)+'\n'+str(name)
    assert pdic['obj_bboxes'].shape[1] in [4,5], str(pdic['obj_bboxes'])+'\n'+str(name)
    for key in listlike_pkl7_keys:
        if key == 'obj_events' and key in pdic and pdic[key] is None: # obj_events is ok if it's None or an empty list
            continue
        __check_same_length_as_numids(pdic,num_ids,key)


def assert_pickledic_has_readable_keys(pdic, name='', allow_extra_keys=None):
    #print(name)
    #print(pdic)
    assert_pickledic_has_minimal_keys(pdic, name=name)
    expected_keys = listlike_pkl7_keys.union(set([ \
                         'frame_img_shape',
                         'frame_num',
                         'detectron_cfg',
                         'detectron_wts',
                        ]))
    if allow_extra_keys is not None:
        assert isinstance(allow_extra_keys,list)  \
            or isinstance(allow_extra_keys,tuple) \
            or isinstance(allow_extra_keys,set),  \
                 str(type(allow_extra_keys))
        elen = len(allow_extra_keys)
        allow_extra_keys = set(allow_extra_keys)
        assert elen == len(allow_extra_keys)
        expected_keys = expected_keys.union(allow_extra_keys)

    actual_keys = set(pdic.keys())
    assert len(actual_keys - expected_keys) == 0, 'check allowed keys, only expected_keys are allowed; got\n' \
                            +str(sorted(list(pdic.keys())))+'\n---- was not expecting '+str(actual_keys - expected_keys) \
                            +'\n'+str(name)


def replace_obj_id_in_pkl(pdic, oldid, newid):
    assert_pickledic_has_readable_keys(pdic)
    assert isinstance(oldid,int),str(type(oldid))
    assert isinstance(newid,int),str(type(newid))
    something_changed = False
    if oldid == newid:
        return pdic, something_changed
    nobjs = int(pdic['obj_ids'].size)
    newwwwwrows = [ii for ii in range(nobjs) if int(pdic['obj_ids'][ii]) == newid]
    replacerows = [ii for ii in range(nobjs) if int(pdic['obj_ids'][ii]) == oldid]
    assert len(replacerows) <= 1, str(replacerows)+', '+str(oldid)+', '+str(newid)+'\n'+str(pdic['obj_ids'])
    # replace object id in 'obj_ids' and 'fcis_dets'
    if len(replacerows) > 0:
        something_changed = True
        for ii in replacerows:
            pdic['obj_ids'][ii] = newid
            if 'fcis_dets' in pdic:
                oldtup = pdic['fcis_dets'][ii]
                assert isinstance(oldtup,tuple) and len(oldtup) == 5, str(oldtup)
                pdic['fcis_dets'][ii] = tuple(list(oldtup[:-1]) + [newid,])
    # replace object id in 'obj_events' since events have a field 'other_objs'
    # also copy events from oldid to newid
    if pdic.get('obj_events') is not None:
        __check_same_length_as_numids(pdic,nobjs,'obj_events')
        # copy events from oldid to newid
        for jj in newwwwwrows:
            for kk in replacerows:
                # make the two lists of events consistent (copy any that don't exist in the other)
                evids_j = {int(evinf['event_id']):evinf for evinf in pdic['obj_events'][jj]}
                evids_k = {int(evinf['event_id']):evinf for evinf in pdic['obj_events'][kk]}
                for evid in set(evids_j.keys()) - set(evids_k.keys()):
                    pdic['obj_events'][kk].append(evids_j[evid])
                for evid in set(evids_k.keys()) - set(evids_j.keys()):
                    pdic['obj_events'][jj].append(evids_k[evid])
                pdic['obj_events'][kk] = sorted(pdic['obj_events'][kk], key=lambda xx:int(xx['event_id']))
                pdic['obj_events'][jj] = sorted(pdic['obj_events'][jj], key=lambda xx:int(xx['event_id']))
                # override duplicate events
                for mm in range(len(pdic['obj_events'][kk])):
                    pdic['obj_events'][kk][mm].update(pdic['obj_events'][jj][mm]) # override old keys with new ones, if there is a conflict
                    pdic['obj_events'][jj][mm] = pdic['obj_events'][kk][mm]       # copy merged dictionary to new
        # replace object id in 'other_objs' fields
        for ii in range(nobjs):
            for eidx in range(len(pdic['obj_events'][ii])):
                evinfo = pdic['obj_events'][ii][eidx]
                assert isinstance(evinfo,dict), str(type(evinfo))
                otherobjs = list([int(el) for el in evinfo['other_objs']])
                for jj in range(len(otherobjs)):
                    if otherobjs[jj] == oldid:
                        otherobjs[jj] = newid
                        something_changed = True
                evinfo['other_objs'] = set(otherobjs)
                pdic['obj_events'][ii][eidx] = evinfo
    return pdic, something_changed

def __delete_rows_from_pkl_entry(pdic, key, rows):
    assert isinstance(pdic,dict),str(type(pdic))
    assert isinstance(key, str), str(type(key))
    assert isinstance(rows,list),str(type(rows))

    rows = sorted(list([int(vv) for vv in rows]), reverse=True)
    if key in pdic:
        if isinstance(pdic[key], np.ndarray):
            pdic[key] = np.delete(pdic[key], rows, axis=0)
        else:
            assert isinstance(pdic[key],list), str(type(pdic[key]))
            for rr in rows:
                del pdic[key][rr]
    return pdic


# use_this_older_objs_ids_reference_to_cleanup:
#     we may want to first "replace_obj_id_in_pkl", like ids [1,2,3] --> [1,2,2]
#     then we would want to clean up the redundant duplicate,
#     which we can do only by referring to the original [1,2,3] to cleanup the 3 (where 3 is provided by seldets_track_ids)
#
def delete_objs_from_pkl(pdic, seldets_track_ids, use_this_older_objs_ids_reference_to_cleanup=None):
    assert_pickledic_has_readable_keys(pdic)
    for el in seldets_track_ids:
        assert isinstance(el,int), str(type(el))+', '+str(type(seldets_track_ids))
    if use_this_older_objs_ids_reference_to_cleanup is None:
        use_this_older_objs_ids_reference_to_cleanup = copy(pdic['obj_ids'])
    else:
        assert isinstance(use_this_older_objs_ids_reference_to_cleanup,np.ndarray), \
                str(type(use_this_older_objs_ids_reference_to_cleanup))
    nobjs = int(use_this_older_objs_ids_reference_to_cleanup.shape[0])
    assert nobjs == int(pdic['obj_classes'].shape[0]), str(nobjs)+', '+str(pdic['obj_classes'].shape)

    delete_these_rows = []
    for jj in range(nobjs):
        if int(use_this_older_objs_ids_reference_to_cleanup[jj]) in seldets_track_ids:
            delete_these_rows.append(jj)
    if len(delete_these_rows) == 0:
        return pdic, 0
    for key in listlike_pkl7_keys:
        pdic = __delete_rows_from_pkl_entry(pdic, key, delete_these_rows)
    # remove object id in 'obj_events' since events have a field 'other_objs'
    nobjs = int(pdic['obj_ids'].size)
    for ii in range(nobjs):
        if pdic.get('obj_events') is not None:
            __check_same_length_as_numids(pdic,nobjs,'obj_events')
            for eidx in range(len(pdic['obj_events'][ii])):
                evinfo = pdic['obj_events'][ii][eidx]
                assert isinstance(evinfo,dict), str(type(evinfo))
                otherobjs = list([int(el) for el in evinfo['other_objs']])
                for jj in reversed(range(len(otherobjs))):
                    if otherobjs[jj] in seldets_track_ids:
                        del otherobjs[jj]
                evinfo['other_objs'] = set(otherobjs)
                pdic['obj_events'][ii][eidx] = evinfo
    return pdic, len(delete_these_rows)


def read_pkl7_file(filepath, allow_extra_keys=None):
    assert os.path.isfile(filepath), filepath
    assert filepath.endswith('.pkl7'), filepath
    assert os.path.getsize(filepath) > 10, str(filepath)
    pickledic = None
    try:
        if sys.version_info[0] < 3:
            # logger.info("\n\n[info pickledic_utils] PYTHON 3")
            with open(filepath,'rb') as infile:
                pickledic = pickle.load(infile, encoding="utf-8")
        else:
            # with open(filepath, "rb") as infile:
            #     pickledic = pickle.load(infile, encoding='latin1')
            # logger.info("\n\n[info pickledic_utils] PYTHON>=3 ")
            with open(filepath, 'rb') as infile:
                u = pickle._Unpickler(infile)
                u.encoding = 'latin1'
                pickledic = u.load()
                # logger.info("pickledic: {}".format(pickledic))
    except:
        logger.info("\n\n >>> filepath: {}".format(filepath))
        # with open(filepath) as infile:
        #     pickledic = pickle.load(infile)
    if pickledic is None:
        logger.warning("\n\n >>>File: \n\t{} \nhas an invalid dictionary \n<<\n\n".format(filepath))

    #assert_pickledic_has_minimal_keys(pickledic) # weaker condition
    assert_pickledic_has_readable_keys(pickledic, name=os.path.basename(filepath), allow_extra_keys=allow_extra_keys)
    return pickledic

def check_pkl7_file(filepath, allow_extra_keys=None):
    assert os.path.isfile(filepath), filepath
    assert filepath.endswith('.pkl7'), filepath
    assert os.path.getsize(filepath) > 10, str(filepath)
    pickledic = None
    try:
        if sys.version_info[0] < 3:
            # logger.info("\n\n[info pickledic_utils] PYTHON 3")
            with open(filepath,'rb') as infile:
                pickledic = pickle.load(infile, encoding="utf-8")
        else:
            # with open(filepath, "rb") as infile:
            #     pickledic = pickle.load(infile, encoding='latin1')
            # logger.info("\n\n[info pickledic_utils] PYTHON>=3 ")
            with open(filepath, 'rb') as infile:
                u = pickle._Unpickler(infile)
                u.encoding = 'latin1'
                pickledic = u.load()
                # logger.info("pickledic: {}".format(pickledic))
    except:
        logger.info("\n\n >>> filepath: {}".format(filepath))
        # with open(filepath) as infile:
        #     pickledic = pickle.load(infile)
    if pickledic is None:
        return False
    else:
        assert_pickledic_has_minimal_keys(pickledic) # weaker condition
        #assert_pickledic_has_readable_keys(pickledic, name=os.path.basename(filepath), allow_extra_keys=allow_extra_keys)
        return True


def bbox_and_mask_for_obj(pdic, obidx):
    conf = 1.
    if pdic['obj_bboxes'].shape[1] == 5:
        conf = float(pdic['obj_bboxes'][obidx,4])
    roundedbbox = [int(round(bb)) for bb in list(pdic['obj_bboxes'][obidx,:4])] + [conf,]
    if 'fcis_masks' in pdic.keys():
        if pdic['fcis_dets'][obidx] is None:
            assert pdic['fcis_masks'][obidx] is None, str(pdic['fcis_dets'][obidx])
            return (0,0,0,0,0), None, None # bbox, fc_mask, fcmaskshape
        else:
            #          [col0,row0,col1,row1]         + [confidence,]
            bbox = list(pdic['fcis_dets'][obidx][2]) + [pdic['fcis_dets'][obidx][1],]
            # bbox,           fc_mask,                fcmaskshape
            return bbox, pdic['fcis_masks'][obidx], pdic['fcis_masks'][obidx].shape
    else:
        # bbox, fc_mask, fcmaskshape
        return roundedbbox, None, None


def confidence_for_bbox(bbox):
    if len(bbox) == 5:
        return float(bbox[4])
    else:
        return 1.
def class_idx_for_row(class_arr, row_idx):
    try:
        classidx = int(np.argmax(class_arr[row_idx,:],axis=0))
    except IndexError:
        classidx = int(class_arr[row_idx])
    return classidx

#-------------------------------------------------------------------------------------
# note: fc_dets format: list of tuples, each like
#           (objclass, detscore, bbox, maskshape, trackidx)
#       where bbox is (col0, row0, col1, row1)

def pickledic_to_drawable_fcis(pdic):
    assert_pickledic_has_minimal_keys(pdic)
    fc_imshape = pdic['frame_img_shape']
    if fc_imshape[0] > fc_imshape[1]:
        print("warning: image with unusual aspect ratio " \
            +str(float(fc_imshape[1])/float(fc_imshape[0])) \
            +", is it a vertical video? shape (height,width) == "+str(fc_imshape))
    fc_dets  = []
    fc_masks = None

    objs = [bbox_and_mask_for_obj(pdic,ii) for ii in range(pdic['obj_ids'].shape[0])]
    if len(objs) <= 0:
        return fc_imshape, fc_dets, fc_masks

    bboxes, fc_masks, fcmaskshapes = zip(*objs)
    assert len(bboxes) == len(fc_masks), str(len(bboxes))+' vs '+str(len(fc_masks))
    assert len(bboxes) == len(fcmaskshapes), str(len(bboxes))+' vs '+str(len(fcmaskshapes))

    newbb = [None for ii in range(len(bboxes))]
    for ii in range(len(bboxes)):
        assert isinstance(bboxes[ii],list) or isinstance(bboxes[ii],tuple), str(type(bboxes[ii]))
        assert len(bboxes[ii]) in [4,5], str(len(bboxes[ii]))
        if isinstance(bboxes[ii][0],np.float32) and isinstance(bboxes[ii][1],np.float32):
            conf = confidence_for_bbox(bboxes[ii])
            newbb[ii] = [int(round(bboxes[ii][jj])) for jj in range(4)] + [float(conf),]
        else:
            newbb[ii] = bboxes[ii]

        assert isinstance(newbb[ii][0],int), str(type(newbb[ii][0]))+', '+str(newbb[ii])
        assert isinstance(newbb[ii][1],int), str(type(newbb[ii][1]))+', '+str(newbb[ii])
        assert isinstance(newbb[ii][2],int), str(type(newbb[ii][2]))+', '+str(newbb[ii])
        assert isinstance(newbb[ii][3],int), str(type(newbb[ii][3]))+', '+str(newbb[ii])

    for ii in range(pdic['obj_ids'].shape[0]):
        detscore = confidence_for_bbox(newbb[ii])
        classidx = class_idx_for_row(pdic['obj_classes'], ii)
        fc_dets.append((classidx,
                        detscore,
                        [int(newbb[ii][jj]) for jj in range(4)],
                        fcmaskshapes[ii],
                        int(pdic['obj_ids'][ii])
                    ))
    return fc_imshape, fc_dets, fc_masks
