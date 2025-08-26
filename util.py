
## util
import numpy as np
from sklearn.cluster import DBSCAN
from sklearn import datasets
from collections import Counter
import open3d as o3d
import os
import string
import glob
import random
import copy
import itertools

from numba import jit

from Bio.PDB import PDBParser,MMCIFParser, Superimposer
from Bio.PDB import Structure, Model, Chain,PDBIO
from Bio.PDB.mmcifio import MMCIFIO
from dataclasses import dataclass
from scipy.spatial import KDTree
from concurrent.futures import ThreadPoolExecutor, ProcessPoolExecutor, as_completed

def prepare_points(source_points,ds=0.0,radius=10.0,max_nn_for_normal=10,max_nn_for_feature=10):
    source = o3d.geometry.PointCloud()
    source.points = o3d.utility.Vector3dVector(source_points)
    #Downsampling
    if ds > 0.0: #Downsample
        source = source.voxel_down_sample(ds)
    source.estimate_normals(search_param=o3d.geometry.KDTreeSearchParamHybrid(radius=radius, max_nn=max_nn_for_normal))
    source_fpfh = o3d.pipelines.registration.compute_fpfh_feature(
        source, o3d.geometry.KDTreeSearchParamHybrid(radius=radius, max_nn=max_nn_for_feature))
    return source, source_fpfh

def execute_ransac(
        source, source_fpfh,
        target, target_fpfh,
        distance_threshold=2.0,
        max_iteration=1000000000,
        confidence=0.999
    ):

    result = o3d.pipelines.registration.registration_ransac_based_on_feature_matching(
        source, target, source_fpfh, target_fpfh,False, distance_threshold,
        o3d.pipelines.registration.TransformationEstimationPointToPoint(),
        3,  #Number of Minimum points
        [o3d.pipelines.registration.CorrespondenceCheckerBasedOnEdgeLength(0.95), #check edge ratio
        o3d.pipelines.registration.CorrespondenceCheckerBasedOnDistance(distance_threshold)],
        o3d.pipelines.registration.RANSACConvergenceCriteria(max_iteration,confidence)
    )
    return result

def translate_model(model,tvec):
    for atom in model.get_atoms():
        atom.transform(np.eye(3),tvec)

def cal_center_of_mass(model):
    atom_coords = [atom.get_coord() for atom in model.get_atoms()]
    com = np.mean(atom_coords,axis=0)
    return com

def cal_max_dist(model):
    max_dist = 0.0
    com = cal_center_of_mass(model)
    for atom in model.get_atoms():
        distance = np.linalg.norm(atom.get_coord() - com)
        max_dist = max(max_dist,distance)
    return max_dist

def execute_fast_global_registration(
        source, source_fpfh,
        target, target_fpfh,
        distance_threshold=2.0,
        max_iteration=1000000000,
        confidence=0.999):
    result = o3d.pipelines.registration.registration_fgr_based_on_feature_matching(
         source, target, source_fpfh, target_fpfh,
         o3d.pipelines.registration.FastGlobalRegistrationOption(
             maximum_correspondence_distance=distance_threshold,
             iteration_number = max_iteration,
             use_absolute_scale = True
             
         )
    )
    return result

def find_knn_from_target(
        source, source_fpfh,
        target, target_fpfh,n_neighbor):
    # KDTreeの構築
    target_features = np.asarray(target_fpfh.data).T
    kdtree = KDTree(target_features)

    source_features = np.asarray(source_fpfh.data).T

    source_list = []
    target_list = []
    pairs_list=[]

    for i, feature_a in enumerate(source_features):
        distances, indices = kdtree.query(feature_a, k=n_neighbor)  # 最も近い100個の点を探索
        for idx in indices:
            pairs_list.append([i, idx])  # iは点群Aの点のインデックス、idxは点群Bの点のインデックス

    pairs_list = o3d.utility.Vector2iVector(pairs_list)
    return pairs_list

#List based fitting
def execute_ransac_corr(
        source, source_fpfh,
        target, target_fpfh,
        nn=10,
        distance_threshold=2.0,
        max_iteration=1000000000,
        confidence=0.999
    ):

    corr = find_knn_from_target(source, source_fpfh,target, target_fpfh,nn)

    result = o3d.pipelines.registration.registration_ransac_based_on_correspondence(
        source, target,corr,distance_threshold,
        o3d.pipelines.registration.TransformationEstimationPointToPoint(),
        3,  #Number of Minimum points
        [o3d.pipelines.registration.CorrespondenceCheckerBasedOnEdgeLength(0.90), #check edge ratio
        o3d.pipelines.registration.CorrespondenceCheckerBasedOnDistance(distance_threshold)],
        o3d.pipelines.registration.RANSACConvergenceCriteria(max_iteration,confidence)
    )
    return result

#List based fast-fitting
def execute_fgr_corr(
        source, source_fpfh,
        target, target_fpfh,
        nn=10,
        distance_threshold=2.0,
        max_iteration=1000000000,
        confidence=0.999
    ):

    corr = find_knn_from_target(source, source_fpfh,target, target_fpfh,nn)

    result = o3d.pipelines.registration.registration_fgr_based_on_correspondence(
        source, target,corr,
        o3d.pipelines.registration.FastGlobalRegistrationOption(
            maximum_correspondence_distance=distance_threshold,
            use_absolute_scale=True,
            iteration_number=100000,decrease_mu=True,tuple_test=True,
            maximum_tuple_count=10000,tuple_scale=0.90
            )
    )
    return result

def feature_based_counting(source_tree, target_fpfh,threshold):
    
    #source_features = np.array(source_fpfh.data).T
    target_features = np.asarray(target_fpfh.data).T
    
    #tree = KDTree(target_features)
    
    distances, _ = source_tree.query(target_features,k=1)

    count = np.sum(distances<=threshold)
    #print(max(distances),min(distances))
    return count

def ScoringModels(sdata,tpt,ALI_DATA):
    sdata = sorted(sdata,key=lambda sdata:sdata["mid"])

    #Scoring Alignments
    for idx,inp in enumerate(ALI_DATA):
        ali = inp["alignment"]
        #print(ali)
        #inp["score"]=len(ali)
        mid = inp["mid"] 
        pcd1 = o3d.geometry.PointCloud()
        xs = sdata[mid]["coords"] #Original Coords
        pcd1.points = o3d.utility.Vector3dVector(xs)
        pcd2 = tpt
        estimation_method = o3d.pipelines.registration.TransformationEstimationPointToPoint()
        transformation = estimation_method.compute_transformation(
                    pcd1, pcd2,o3d.utility.Vector2iVector(ali))
        pcd3 = pcd1.transform(transformation)
        ##GDT-HA Like score pcd3 vs pcd2
        dtbl=[]
        for x,y in ali:
            #source ve target
            distance = np.linalg.norm(pcd3.points[x] - pcd2.points[y])
            #print(distance)
            dtbl.append(distance)
        dtbl = np.array(dtbl)
        gdt=len(dtbl[dtbl<0.5]) + len(dtbl[dtbl<1.0]) + len(dtbl[dtbl<2.0]) + len(dtbl[dtbl<4.0])
        inp["score"]=gdt
        inp["dtbl"]=dtbl
    #sort by score
    ALI_DATA = sorted(ALI_DATA,key=lambda x: x["score"],reverse=True)

def cal_LDDT(pt1,pt2,pt2_tree,r0,dcut,dcut_array):
    #Compute NN alignment
    pt1_tree = o3d.geometry.KDTreeFlann(pt1)
    ali=[]
    all_dtbl=[]
    for pt1_idx,point in enumerate(pt1.points):
        [k,idx,d] = pt2_tree.search_knn_vector_3d(point,1)
        nn_idx = idx[0]
        nn_dist = d[0]
        #print(f'{pt1_idx}:{nn_idx} d={nn_dist} {k}')
        all_dtbl.append({'target_node':nn_idx,'dist':nn_dist})
        if nn_dist <=dcut:
            ali.append([pt1_idx,nn_idx])

    #Local LDDT
    #print(f'L={len(ali)}')
    LDDT_cnt = 0
    local_LDDT=[]
    N_pair = 0
    for x,y in ali:
        #Detect pairs in pt1
        center_point = np.asarray(pt1.points[x])
        #find within r0 distance
        [k,neigbors,d] = pt1_tree.search_radius_vector_3d(center_point,r0)
        d = np.sqrt(d)
        x_dtbl=[]
        y_dtbl=[]
        for i in range(len(neigbors)):
            #x - x_n
            x_d = d[i]
            x_n = neigbors[i]
            
            #print(f'PAIR{i} {neigbors[i]} d:{d[i]}')
            #print(f'PAIR{i} {x}:{k[i]} d:{d[i]}')

            #y - y_n
            y_n = all_dtbl[x_n]['target_node']
            deviation = all_dtbl[x_n]['dist']

            if deviation > dcut:
                continue
            y_d = np.linalg.norm(pt2.points[y] - pt2.points[y_n])
            #print(f'PAIR{i} {x}:{x_n} d:{x_d}  VS {y}:{y_n} d:{y_d}')
            x_dtbl.append(x_d)
            y_dtbl.append(y_d)
        xy_dtbl = abs(np.array(x_dtbl)-np.array(y_dtbl))
        hit_cnt=0
        for cut in dcut_array:
            hit_cnt += len([i for i in xy_dtbl if i <= cut])
        #print(f'Hit:{hit_cnt-4}/{(len(neigbors)-1)*4}')

        local_LDDT.append((hit_cnt-4)/((len(neigbors)-1)*4))
        LDDT_cnt += hit_cnt
        N_pair += len(neigbors)-1
    #global_LDDT = LDDT_cnt/(4.0*N_pair)
    global_LDDT = LDDT_cnt
    return global_LDDT,local_LDDT


def cal_LDDT_with_ali(ali,
                      s_tbl,s_dtbl,
                      t_tbl,t_dtbl,dcut_array):

    #Dict
    ali_dic={}
    for x,y in ali:
        ali_dic[x]=y

    #Local LDDT
    LDDT_cnt = 0
    Expected_cnt=0
    local_LDDT=[]
    local_LDDT_raw=[]
    local_expect_cnt=[]
    N_pair = 0
    for x,y in ali:
        #source
        xdtbl = s_dtbl[x] #distance from x
        xtbl = s_tbl[x] #neighbors from x

        ydtbl = t_dtbl[y] #distance from y
        ytbl = t_tbl[y] #neighbors from y

        #print(len(xtbl),len(ytbl))

        x_dtbl=[]
        y_dtbl=[]
        for x_n,x_d in zip(xtbl,xdtbl):
            if x_n in ali_dic:
                y_n = ali_dic[x_n]
            else:
                continue

            if y_n in ytbl:
                y_n_idx = np.where(ytbl == y_n)[0]
                y_d = ydtbl[y_n_idx[0]]
            else:
                continue
            #print(f'PAIR {x}:{x_n} d:{x_d}  VS {y}:{y_n} d:{y_d}')
            x_dtbl.append(x_d)
            y_dtbl.append(y_d)
        xy_dtbl = np.abs(np.array(x_dtbl)-np.array(y_dtbl))
        hit_cnt=0
        for cut in dcut_array:
            hit_cnt += len([i for i in xy_dtbl if i <= cut])
            #hit_cnt += np.sum(xy_dtbl <= cut)
        #print(f'Hit:{hit_cnt-4}/{(len(xtbl)-1)*4}')

        local_LDDT.append((hit_cnt-4)/((len(xtbl)-1)*4))
        local_LDDT_raw.append(hit_cnt-4)
        local_expect_cnt.append((len(xtbl)-1)*4)

    return np.array(local_LDDT),np.array(local_LDDT_raw),np.array(local_expect_cnt)




#Multi threading
def ScoringModelsLDDT_multi(sdata,tdata,ALI_DATA,Ncpu=4):
    
    sdata = sorted(sdata,key=lambda sdata:sdata["mid"])

    #Scoring Alignments
    with ProcessPoolExecutor(max_workers=Ncpu) as exe:
        futures=[]
        for idx,inp in enumerate(ALI_DATA):
            ali = inp["alignment"]
            mid = inp["mid"] 
            print(f'Computing Score: mid:{mid} {idx}/{len(ALI_DATA)}')
            s_tbl = sdata[mid]["neighbor_tbl"]
            s_dtbl = sdata[mid]["neighbor_dtbl"]
            t_tbl = tdata["neighbor_tbl"]
            t_dtbl = tdata["neighbor_dtbl"]

            finished = exe.submit(cal_LDDT_with_ali,ali,
                                         s_tbl,s_dtbl,t_tbl,t_dtbl,
                                         [0.5,1.0,2.0,4.0])
            futures.append(finished)
            if idx > 10:
                break
            #print(finished.result())
        Ndone=0
        for future in as_completed(futures):
            Ndone = Ndone +1
            print(f"{Ndone} {future.result()}")   
        #inp["score"] = int(sum(lLDDT)*10.0) #Sum of local LDDT to convert int use *10
        #inp["dtbl"]  = lLDDT
        #inp["ave_score"] = sum(lLDDT)/len(lLDDT)
        #print(f'gLDDT={inp["score"]} {len(lLDDT)} Ave={inp["ave_score"]}')
        #if idx > 10:
        #    break
    #sort by score
    ALI_DATA = sorted(ALI_DATA,key=lambda x: x["score"],reverse=True)

def ScoringModelsLDDT(sdata,tdata,ALI_DATA):
    
    sdata = sorted(sdata,key=lambda sdata:sdata["mid"])

    #Scoring Alignments
    for idx,inp in enumerate(ALI_DATA):
        ali = inp["alignment"]
        mid = inp["mid"] 
        print(f'Computing Score: mid:{mid} {idx}/{len(ALI_DATA)}')
        s_tbl = sdata[mid]["neighbor_tbl"]
        s_dtbl = sdata[mid]["neighbor_dtbl"]
        t_tbl = tdata["neighbor_tbl"]
        t_dtbl = tdata["neighbor_dtbl"]

        #pcd1.points = o3d.utility.Vector3dVector(xs)
        #pcd2 = tpt
        lLDDT,rawLDDT,exp_cnt  = cal_LDDT_with_ali(ali,
                                         s_tbl,s_dtbl,t_tbl,t_dtbl,
                                         [0.5,1.0,2.0,4.0])
        #Model Based Score, small model tend to have high LDDT
        #inp["score"] = int(sum(lLDDT)*10.0) #Sum of local LDDT to convert int use *10
        inp["score"] = rawLDDT.sum()
        inp["dtbl"]  = lLDDT
        inp["rawLDDT"] = rawLDDT
        inp["exp_cnt"] = exp_cnt
        #inp["ave_score"] = sum(lLDDT)/len(lLDDT)
        if exp_cnt.sum()==0:
            inp["ave_score"]=0
        else:
            inp["ave_score"] = inp["score"]/exp_cnt.sum()
        print(f'gLDDT={inp["score"]} {len(lLDDT)} Ave={inp["ave_score"]}')
        #if idx > 10:
        #   break
    #sort by score
    ALI_DATA = sorted(ALI_DATA,key=lambda x: x["score"],reverse=True)

def ScoringModelsLDDT_from_map(sdata,tdata,ALI_DATA):
    
    sdata = sorted(sdata,key=lambda sdata:sdata["mid"])

    #Scoring Alignments
    for idx,inp in enumerate(ALI_DATA):
        ali = inp["rv_alignment"]
        ali_rv = np.array([[y,x] for x,y in ali]) #convert
        mid = inp["mid"] 
        print(f'Computing Score: mid:{mid} {idx}/{len(ALI_DATA)}')
        s_tbl = sdata[mid]["neighbor_tbl"]
        s_dtbl = sdata[mid]["neighbor_dtbl"]
        t_tbl = tdata["neighbor_tbl"]
        t_dtbl = tdata["neighbor_dtbl"]

        #Map Based Score, small model tend to have high LDDT
        gLDDT,lLDDT  = cal_LDDT_with_ali(ali_rv,
                                         t_tbl,t_dtbl,s_tbl,s_dtbl,
                                         [0.5,1.0,2.0,4.0])
        #Add map score
        inp["map_score"] = int(sum(lLDDT)*10.0) #Sum of local LDDT to convert int use *10
        inp["map_dtbl"]  = lLDDT
        #inp["ave_score"] = sum(lLDDT)/len(lLDDT)
        print(f'LDDT={inp["score"]} {len(lLDDT)} LDDT_map={inp["map_score"]}')
        #if idx > 10:
        #   break
    #sort by score
    #ALI_DATA = sorted(ALI_DATA,key=lambda x: x["score"],reverse=True)

def GenerateModels(sdata,tpt,ALI_DATA,OutPath,Lfill,put_score=False):
    
    #ChainIdx=string.ascii_uppercase + string.ascii_lowercase + '0123456789'
    sdata = sorted(sdata,key=lambda sdata:sdata["mid"])
    ALI_DATA = sorted(ALI_DATA,key=lambda x: x["score"],reverse=True)
    #ALI_DATA = sorted(ALI_DATA,key=lambda x: x["comb_score"],reverse=True)

    for idx,inp in enumerate(ALI_DATA):
        ali = inp["alignment"]
        mid = inp["mid"] 
        LDDT = inp["dtbl"] #normalized lDDT
        rawLDDT = inp["rawLDDT"] #count of lDDT
        pcd1 = o3d.geometry.PointCloud()
        xs = sdata[mid]["coords"] #Original Coords

        source_residues = sdata[mid]["residues"]
        if put_score==True:
            print("Score   :",LDDT)
            print("cntScore:",rawLDDT)
            #init residues
            for res in source_residues:
                #print(res)
                for atom in res:
                    atom.bfactor = 0.00

            #Assign highest LDDT to the residues
            for (i,j),l in zip(ali,LDDT):
                #print(i,j,l)
                for atom in source_residues[i]:
                    if atom.bfactor < l:
                        atom.bfactor = l

        pcd1.points = o3d.utility.Vector3dVector(xs)
        #pcd1 = sdata[mid]["points"]
        pcd2 = tpt

        print(f'ALI: {ali}')
        #print(f'DTB: {dtbl}')
        ali = np.array(ali)
        estimation_method = o3d.pipelines.registration.TransformationEstimationPointToPoint()
        transformation = estimation_method.compute_transformation(
                    pcd1, pcd2,o3d.utility.Vector2iVector(ali))
        pcd3 = pcd1.transform(transformation)
        rmse = estimation_method.compute_rmse(
                pcd3, pcd2,o3d.utility.Vector2iVector(ali))

        #cid = 'A' 
        new_structure=Structure.Structure('new_structure')
        new_model = Model.Model(0)
        new_structure.add(new_model)
        aligned_index_s = np.unique(ali[:,0])
        print(f'mid:{mid} source: {len(aligned_index_s)}')
        selected_residues = [source_residues[res] for res in aligned_index_s]

        unique_residues = []
        [unique_residues.append(item) for item in selected_residues if item not in unique_residues]
        
        #print(f'RMSD= {rmse} SCORE= {inp["score"]} {inp["map_score"]} Comb_score={inp["comb_score"]} LEN= {len(unique_residues)}')
        print(f'RMSD= {rmse} SCORE= {inp["score"]} AVE={inp["ave_score"]} LEN= {len(unique_residues)}')
        if inp["score"] < 0:
            continue
        selected_residues = unique_residues

        cid = selected_residues[0].parent.id
        new_chain = Chain.Chain(cid)
        new_model.add(new_chain)

        for res in selected_residues:
            #print('ADD',res.id)

            if cid != res.parent.id:
                cid = res.parent.id
                new_chain = Chain.Chain(cid)
                new_model.add(new_chain)

            new_residue = res.copy()
            for atom in new_residue:
                atom.coord = np.dot(transformation[:3,:3], atom.coord) + transformation[:3,3]
            new_chain.add(new_residue)

        io = PDBIO()
        io.set_structure(new_structure)
        #io.save(f'{OutPath}/Fit_{idx}_{mid}_{inp["score"]}.pdb')
        io.save(f'{OutPath}/Fit_{idx}_{mid}_{inp["seg"]}_{inp["score"]}_{inp["eps"]}_{inp["samples"]}.pdb')
        #io.save(f'{OutPath}/Fit_{idx}_{mid}_{inp["comb_score"]}_{inp["eps"]}_{inp["samples"]}.pdb')
        #io = MMCIFIO()
        #io.set_structure(new_structure)
        #io.save(f'{OutPath}/Fit_{idx}_{mid}.cif')

def SaveDomainModels(sdata,OutPath):
    
    #ChainIdx=string.ascii_uppercase + string.ascii_lowercase + '0123456789'
    sdata = sorted(sdata,key=lambda sdata:sdata["mid"])

    for idx,inp in enumerate(sdata):
        new_structure=Structure.Structure('new_structure')
        new_model = Model.Model(0)
        new_structure.add(new_model)

        selected_residues = inp["residues"]
        unique_residues = []
        [unique_residues.append(item) for item in selected_residues if item not in unique_residues]
        selected_residues = unique_residues
        cid = selected_residues[0].parent.id
        new_chain = Chain.Chain(cid)
        new_model.add(new_chain)

        for res in selected_residues:
            #print('ADD',res.id)

            if cid != res.parent.id:
                cid = res.parent.id
                new_chain = Chain.Chain(cid)
                new_model.add(new_chain)

            new_residue = res.copy()
            new_chain.add(new_residue)

        io = PDBIO()
        io.set_structure(new_structure)
        io.save(f'{OutPath}/Dom_{idx}.pdb')

def nr_alidata(ALI_DATA):
    if len(ALI_DATA) == 1:
        return ALI_DATA
    uniq_ALI_DATA=[]
    for i in range(len(ALI_DATA)-1):
        al1 = ALI_DATA[i]
        nr = True
        for j in range(i+1,len(ALI_DATA)):
            al2 = ALI_DATA[j]
            if al1["mid"] == al2["mid"] and al1["alignment"] == al2["alignment"]:
                #print(i,j)
                #print(f'al1= {al1["alignment"]}')
                #print(f'al2= {al2["alignment"]}')
                nr = False
        if nr == True:
            print(f'NR{i}')
            uniq_ALI_DATA.append(al1)
    return uniq_ALI_DATA

def nr_alidata_ca(sdata,INP_DATA,NR=0.9,AveLDDT_cut=0.4):
    #ALI_DATA = copy.deepcopy(INP_DATA)
    ALI_DATA = INP_DATA
    #Sort by score
    sdata = sorted(sdata,key=lambda sdata:sdata["mid"])
    #low -> high
    ALI_DATA = sorted(ALI_DATA,key=lambda ALI_DATA:ALI_DATA["tmp_ave_score"])

    if len(ALI_DATA) == 1:
        return ALI_DATA

    for idx,inp in enumerate(ALI_DATA):
        ali = np.array(inp["alignment"])
        mid = inp["mid"] 
        source_residues = sdata[mid]["residues"]
        aligned_index_s = np.unique(ali[:,0])
        aligned_index_t = np.unique(ali[:,1])
        #print(f'mid:{mid} source: {len(aligned_index_s)}')
        selected_residues = [source_residues[res] for res in aligned_index_s]
        #print(selected_residues)
        #save unique resiude IDs
        #unique_residues = []
        unique_residues = [item.id[1] for item in selected_residues]
        #[unique_residues.append(item.id[1]) for item in selected_residues if item not in unique_residues]
        #print(unique_residues)
        unique_residues = np.array(unique_residues)
        unique_residues = np.unique(unique_residues)
        unique_residues.sort()
        aligned_index_t.sort()
        inp["res_id"]=unique_residues
        inp["node_id"]=aligned_index_t
        Lali= len(inp["alignment"])
        #Sco = inp["score"]
        #inp["AveLDDT"]=0.1*Sco/Lali
        inp["NR"]=True #NR flag
        #print(f"{idx} {inp['tmp_ave_score']} {inp['res_id']}")


    #Residue ID based
    uniq_ALI_DATA=[]
    for idx1,al1 in enumerate(ALI_DATA):
        if al1["NR"]==False:
            continue
        for idx2,al2 in enumerate(ALI_DATA):
            if idx1 >=idx2:
                continue
            if al2["NR"]==False:
                continue
            if al1["mid"] != al2["mid"]:
                continue

            union_res = np.union1d(al1["res_id"],al2["res_id"])
            and_res = np.intersect1d(al1["res_id"],al2["res_id"])
            Rres = 0.0
            if len(union_res) > 0:
                Rres = len(and_res)/len(union_res)
            if Rres < NR:
                continue

            union_node = np.union1d(al1["node_id"],al2["node_id"])
            and_node = np.intersect1d(al1["node_id"],al2["node_id"])

            Rnode = 0.0
            if len(union_node)>0:
                Rnode = len(and_node)/len(union_node)


            if Rres>=NR and Rnode >=NR:
                print(f"Remove {idx1}:{idx2} NR:{Rres} and {Rnode}")
                #keep al2 (higher score)
                al1["NR"]=False #remove
                break
        if al1["NR"]==True:
            uniq_ALI_DATA.append(al1)
    return uniq_ALI_DATA


def LoadLDPfile(pdb2_path,search_voxel_size=10.0,downsample_size=1.0,
                radius=10.0,max_nn_for_normal=100,max_nn_for_feature=100,
                clash_dist=2.0,local_segment_distance=10.0,
                r0=15.0,):
    if pdb2_path.endswith('.pdb'):
        parser = PDBParser(QUIET=True)
    if pdb2_path.endswith('.cif'):
        parser = MMCIFParser(QUIET=True)
    #print(f"DownsampleSize for LDPs={downsample_size}")
    # Read the second structure
    structure2 = parser.get_structure("Structure2", pdb2_path)
    atoms2 = [atom for atom in structure2.get_atoms()]
    cd2 = [atm.coord for atm in atoms2 if atm.get_name()=='CA']

    #target_data = {'atoms':atoms2,'coords':cd2}
    xt = np.array(cd2) #target

    tpt,tft = prepare_points(xt,ds=downsample_size,radius=radius,max_nn_for_normal=max_nn_for_normal,max_nn_for_feature=max_nn_for_feature)

    #Downsampling for segmentation
    downsampled_tpt = tpt.voxel_down_sample(search_voxel_size)
    print(f'#TARGET: {len(tpt.points)} SearchSpace: {len(downsampled_tpt.points)}')

    #pre-compute clash neighbors
    tpt_tree = o3d.geometry.KDTreeFlann(tpt)

    #Compute neighbor r0 data and distance for clash check
    clash_tbl=[]
    clash_dtbl=[]
    for center_point in tpt.points:
        [k,neighbors,d] = tpt_tree.search_radius_vector_3d(center_point,clash_dist)
        d = np.sqrt(d)
        clash_tbl.append(neighbors)
        clash_dtbl.append(d)

    #Compute neighbor for LDDT
    neighbor_tbl=[]
    neighbor_dtbl=[]
    for center_point in tpt.points:
        [k,neighbors,d] = tpt_tree.search_radius_vector_3d(center_point,r0)
        d = np.sqrt(d)
        #Sort by index
        neighbors = np.array(neighbors)
        sorted_idx = np.argsort(neighbors)
        neighbor_tbl.append(neighbors[sorted_idx])
        neighbor_dtbl.append(d[sorted_idx])

    #Compute segmentation index
    def cal_sim(l1,l2):
        #set1 = np.unique(l1)
        #set2 = np.unique(l2)
        set1 = l1
        set2 = l2
        inter = np.intersect1d(set1,set2)
        union = np.union1d(set1,set2)
        if len(union) == 0:
            return 0
        return len(inter)/len(union)

    seg_idx_list=[]
    for ds_idx, center_point in enumerate(downsampled_tpt.points):
        k, seg_idx, _ = tpt_tree.search_radius_vector_3d(center_point,local_segment_distance)
        seg_idx=sorted(seg_idx)
        seg_idx_list.append(np.array(seg_idx))
    
    target_data={'mid':0,'atoms':[],'coords':cd2,
                'residues':[],'points':tpt,
                'features':tft,'tree':tpt_tree,
                'neighbor_tbl':neighbor_tbl,'neighbor_dtbl':neighbor_dtbl,
                'clash_tbl':clash_tbl,'clash_dtbl':clash_dtbl,
                'downsampled_points':downsampled_tpt,
                'segment_idx_list': seg_idx_list
                }
    #return tpt,tft,downsampled_tpt
    return target_data

def LoadSourceFiles(pdb1_path):
    if pdb1_path.endswith('.pdb'):
        parser = PDBParser(QUIET=True)
    if pdb1_path.endswith('.cif'):
        parser = MMCIFParser(QUIET=True)

    # Read the source structures
    # Re-assign chain-IDs
    combined_structure = Structure.Structure('combined')
    ChainIdx=string.ascii_uppercase + string.ascii_lowercase + '0123456789'
    current_cididx=0
    for i, pdb_file in enumerate(pdb1_path.split(',')):
        print(f'{i}:{pdb_file}')
        for pdb_path in glob.glob(pdb_file):
            structure = parser.get_structure(f'Structure_{i}_{current_cididx}', pdb_path)
            model = next(structure.get_models()).copy()
            model.id = current_cididx
            inp_cididx=0
            for chain in model:
                #print(chain.id)
                #chain.id = ChainIdx[current_cididx]
                chain.id = ChainIdx[inp_cididx]
                inp_cididx += 1
                current_cididx += 1
            
            combined_structure.add(model)
    return combined_structure

def comp_source_data(combined_structure,
                     radius=10.0,max_nn_for_normal=100,max_nn_for_feature=100,
                     ca_mode=True,
                     pLDDT=0.00):
    source_data =[]

    #use all models
    for idx,model in enumerate(combined_structure):
        atoms1 = [atom for atom in model.get_atoms() if atom.get_bfactor()>=pLDDT]
        if ca_mode == True:    
            cd1 = [atm.coord for atm in atoms1 if atm.get_name()=='CA']
            source_residues = [atm.get_parent() for atm in atoms1 if atm.get_name()=='CA']
        else:#Main-chain mode
            cd1 = [atm.coord for atm in atoms1 if atm.get_name()=='CA' or atm.get_name()=='N' or atm.get_name()=='C']
            source_residues = [atm.get_parent() for atm in atoms1 if atm.get_name()=='CA' or atm.get_name()=='N' or atm.get_name()=='C']
        
        #Do not downsample PDB models
        spt,sft = prepare_points(np.array(cd1),ds=0.0,radius=radius,max_nn_for_normal=max_nn_for_normal,max_nn_for_feature=max_nn_for_feature)
        
        source_features = np.asarray(sft.data).T
        tree = KDTree(source_features)
        source_data.append({'mid':idx,'atoms':atoms1,'coords':cd1,
                            'residues':source_residues,'points':spt,
                            'features':sft,'feature_tree':tree
                            })
        #Check Size
        print(f'#POINTS {len(spt.points)} COORDs:{len(source_residues)}')

    return source_data

#split domains using DBSCAN
def comp_source_data_domains(combined_structure,
                     radius=10.0,max_nn_for_normal=100,max_nn_for_feature=100,
                     ca_mode=False,
                     pLDDT=0.00,
                     alpha=1.0,dbscan_samples=5,dbscan_eps=5.0,
                     r0=15.0):

    dbscan = DBSCAN(eps=dbscan_eps, min_samples=dbscan_samples)

    source_data =[]
    domain_idx=0
    #use all models
    for idx,model in enumerate(combined_structure):
        atoms1 = [atom for atom in model.get_atoms() if atom.get_bfactor()>=pLDDT]
        #if ca_mode == True:    
        #    cd1 = [atm.coord for atm in atoms1 if atm.get_name()=='CA']
        #    weights = [atm.get_bfactor() for atm in atoms1 if atm.get_name()=='CA']
        #    source_residues = [atm.get_parent() for atm in atoms1 if atm.get_name()=='CA']
        #else:#Main-chain mode
        #    cd1 = [atm.coord for atm in atoms1 if atm.get_name()=='CA' or atm.get_name()=='N' or atm.get_name()=='C']
        #    weights = [atm.get_bfactor() for atm in atoms1 if atm.get_name()=='CA' or atm.get_name()=='N' or atm.get_name()=='C']
        #    source_residues = [atm.get_parent() for atm in atoms1 if atm.get_name()=='CA' or atm.get_name()=='N' or atm.get_name()=='C']
        cd1 = [atm.coord for atm in atoms1 if atm.get_name()=='CA' or atm.get_name()=='N' or atm.get_name()=='C']
        atom_names = [atm.get_name() for atm in atoms1 if atm.get_name()=='CA' or atm.get_name()=='N' or atm.get_name()=='C']
        weights = [atm.get_bfactor() for atm in atoms1 if atm.get_name()=='CA' or atm.get_name()=='N' or atm.get_name()=='C']
        source_residues = [atm.get_parent() for atm in atoms1 if atm.get_name()=='CA' or atm.get_name()=='N' or atm.get_name()=='C']

        if pLDDT < 0.0: #for non-AF2 model
            print("Non-AF2 model mode")
            weights = [100.0 for atm in atoms1 if atm.get_name()=='CA' or atm.get_name()=='N' or atm.get_name()=='C'] 
            

        #use DBSCAN
        weights = [ i*0.01 for i in weights]
        print(weights)
        cluster_ids = dbscan.fit_predict(cd1,sample_weight=weights)
        cluster_counts = Counter(cluster_ids)


        print(cluster_counts)
        print(cluster_ids)
        #cluster_ids  = np.array(cluster_ids)
        
        for cluster_id in cluster_counts:
            if cluster_id == -1:
                continue
            
            selected_idxs = [i for i, value in enumerate(cluster_ids) if value == cluster_id]
            domain_atoms=[atoms1[i] for i in selected_idxs]
            domain_cd = [cd1[i] for i in selected_idxs]
            domain_res= [source_residues[i] for i in selected_idxs]
            domain_atomnames = [atom_names[i] for i in selected_idxs]

            #Do not downsample PDB models
            spt,sft = prepare_points(np.array(domain_cd),ds=0.0,radius=radius,max_nn_for_normal=max_nn_for_normal,max_nn_for_feature=max_nn_for_feature)
        
            source_features = np.asarray(sft.data).T
            tree = KDTree(source_features)
            spt_tree = o3d.geometry.KDTreeFlann(spt)

            #Index for ransac
            if ca_mode == True:
                ransac_idx = [i for i, atm in enumerate(domain_atomnames) if atm=='CA']
            else:
                ransac_idx = [i for i, atm in enumerate(domain_atomnames)]

            #Compute neighbor r0 data and distance for clash
            neighbor_tbl=[]
            neighbor_dtbl=[]
            for center_point in spt.points:
                [k,neighbors,d] = spt_tree.search_radius_vector_3d(center_point,r0)
                d = np.sqrt(d)
                neighbor_tbl.append(np.array(neighbors))
                neighbor_dtbl.append(np.array(d))
                #print(f"MaxD={max(d)}")
                #print(len(neighbors))

            source_data.append({'mid':domain_idx,'atoms':domain_atoms,'coords':domain_cd,
                            'residues':domain_res,'points':spt,
                            'features':sft,'feature_tree':tree,
                            'neighbor_tbl':neighbor_tbl,'neighbor_dtbl':neighbor_dtbl,
                            'tree': spt_tree,'ransac_idx':ransac_idx
                            })
            #Check Size
            print(f"#DOMAIN_POINTS{domain_idx} {len(spt.points)} COORDs:{len(source_residues)}")
            
            domain_idx = domain_idx + 1

    return source_data



def CombineModels(sdata,tdata,ALI_DATA,tabu_cutoff=0.5,Kpen=30):
    
    #ChainIdx=string.ascii_uppercase + string.ascii_lowercase + '0123456789'
    sdata = sorted(sdata,key=lambda sdata:sdata["mid"])
    #ALI_DATA = sorted(ALI_DATA,key=lambda x: x["score"],reverse=True)

    #COMB_ALI = copy.deepcopy(ALI_DATA)
    COMB_ALI = ALI_DATA
    #combinations = list(itertools.combinations(COMB_ALI,2))

    tabu_list = []
    penalties = []

    for idx1,inp1 in enumerate(COMB_ALI):
        print(f'Check {idx1} {len(tabu_list)}:{len(penalties)}')
        ali1 = np.array(inp1["alignment"])
        sco1 = inp1["score"]
        #sco1 = inp1["comb_score"]
        #print(sco1)
        #set1 = set(ali1[:,1])
        set1 = np.unique(ali1[:,1])

        clash_tbl = []
        for i in set1:
            for j in tdata["clash_tbl"][i]:
                clash_tbl.append(j)
        #set_clash = set(clash_tbl)
        set_clash = np.unique(np.array(clash_tbl))


        for idx2,inp2 in enumerate(COMB_ALI):
            if idx1 >=idx2:
                continue
            ali2 = np.array(inp2["alignment"])
            #set2 = set(ali2[:,1])
            set2 = np.unique(ali2[:,1])
            sco2 = inp2["score"]
            #sco2 = inp2["comb_score"]
            common_elements = np.intersect1d(set_clash,set2)
            Nconf = len(common_elements)
            if Nconf > 0:
                #print(f"{Nconf} {sco1} {sco2} {Kpen}")
                if Nconf/len(set1) >tabu_cutoff and Nconf/len(set2) >tabu_cutoff:
                    tabu = {'idx1':idx1,'idx2':idx2,'Nconf':Nconf}
                    tabu_list.append(tabu)
                elif Nconf*Kpen > sco1 or Nconf*Kpen > sco2:
                    tabu = {'idx1':idx1,'idx2':idx2,'Nconf':Nconf}
                    tabu_list.append(tabu)
                else:
                    #print(f'{idx1}:{idx2} COMF={Nconf}')
                    pen = {'idx1':idx1,'idx2':idx2,'Nconf':Nconf}
                    penalties.append(pen)

    print(f"TABU:{len(tabu_list)} PEN:{len(penalties)}")
    return tabu_list,penalties



#Target points base
def get_alignment_by_dbscan(tpt,dbscan,ali,SizeCutOff,mid):
    OUT_DATA=[]
    aligned_index_s = np.unique(ali[:,0])
    aligned_index_t = np.unique(ali[:,1])
    extracted_coords_target = np.array(tpt.points)
    extracted_coords_target = extracted_coords_target[aligned_index_t]

    cluster_ids = dbscan.fit_predict(extracted_coords_target)
    cluster_counts = Counter(cluster_ids)

    #print(cluster_counts)
    #print(cluster_ids)
    for cluster_id in cluster_counts:
        if cluster_counts[cluster_id] < SizeCutOff:
            continue
        if cluster_id == -1:
            continue
        clst_members = aligned_index_t[cluster_ids==cluster_id]
        #Save alignments source vs target
        new_ali = [[x,y] for x,y in ali if y in clst_members]
        new_ali = sorted(new_ali,key=lambda x: x[0])
        print(f'Hits: ID={cluster_id} SIZE={cluster_counts[cluster_id]} L={len(new_ali)}')
        OUT_DATA.append({"alignment":new_ali,"mid":mid})
    return OUT_DATA


#Based on fitted model and dtbl
import math
def get_alignment_by_dbscan_modelbase(source_data,dbscan,inp,alpha,SizeCutOff):

    mid=inp["mid"]
    ali=np.array(inp["alignment"])
    weights = inp["dtbl"]
    rawLDDT = inp["rawLDDT"]
    exp_cnt= inp["exp_cnt"]

    #Get domain structure using mid
    filtered_data = [ i["points"] for i in source_data if i["mid"]==mid]
    if len(filtered_data)!=1:
        return 0
    #print(filtered_data)
    spt = filtered_data[0]

    OUT_DATA=[]
    if len(ali)==0:
        return OUT_DATA
    
    aligned_index_s = np.array(ali[:,0])

    extracted_coords_source = np.array(spt.points)
    extracted_coords_source = extracted_coords_source[aligned_index_s]

    cluster_ids = dbscan.fit_predict(extracted_coords_source,sample_weight=weights)
    cluster_counts = Counter(cluster_ids)

    #print(cluster_counts)
    #print(cluster_ids)
    for cluster_id in cluster_counts:
        if cluster_counts[cluster_id] < SizeCutOff:
            continue
        if cluster_id == -1:
            continue

        clst_members = aligned_index_s[cluster_ids==cluster_id]
        clst_weights = weights[cluster_ids==cluster_id]

        clst_rawLDDT = rawLDDT[cluster_ids==cluster_id]
        clst_exp_cnt = exp_cnt[cluster_ids==cluster_id]

        #total_score = np.sum(clst_weights) #temp LDDT for aligned region
        
        #Save alignments source vs target
        new_ali = [[x,y] for x,y in ali if x in clst_members]
        new_ali = sorted(new_ali,key=lambda x: x[0])

        #ave_score = total_score/len(new_ali)
        ave_score = clst_rawLDDT.sum()/clst_exp_cnt.sum()

        #print(f'#Hits: ID={cluster_id} SIZE={cluster_counts[cluster_id]} L={len(new_ali)} TMPAveSCO={ave_score}')
        OUT_DATA.append({"alignment":new_ali,"mid":mid,"tmp_ave_score":ave_score})
    return OUT_DATA

def add_reverse_alignments(sdata,tdata,dcut,ALI_DATA):
    
    sdata = sorted(sdata,key=lambda sdata:sdata["mid"])

    #Scoring Alignments
    for idx,inp in enumerate(ALI_DATA):
        ali = inp["alignment"]
        ali = np.array(ali)
        mid = inp["mid"] 
        selected_idx = np.unique(ali[:,0])
        xs = sdata[mid]["coords"] #Original Coords
        #pcd1 = sdata[mid]["points"]
        pcd1 = o3d.geometry.PointCloud()
        pcd1.points = o3d.utility.Vector3dVector(xs)
        pcd2 = tdata["points"]
        #print(f'ALI: {ali}')
        ali = np.array(ali)
        estimation_method = o3d.pipelines.registration.TransformationEstimationPointToPoint()
        transformation = estimation_method.compute_transformation(
                    pcd1, pcd2,o3d.utility.Vector2iVector(ali))
        pcd3 = pcd1.transform(transformation)
        #use only aligned positions
        pcd4 = pcd3.select_by_index(selected_idx)
        s_tree = o3d.geometry.KDTreeFlann(pcd4)
        
        #original_aligned_index_s = np.unique(ali[:,0])
        #print(selected_idx)
        rv_ali = []
        for pcd2_idx,point in enumerate(pcd2.points):
            #[k,nn_idx,d] = s_tree.search_knn_vector_3d(point,1)
            [k,nn_idx,d] = s_tree.search_radius_vector_3d(point,dcut)
            #[k,nn_idx,d] = s_tree.search_hybrid_vector_3d(point,dcut,1)
            if k == 0:
                continue
            #print(f"{pcd2_idx},{nn_idx[0]} {d[0]}")
            rv_ali.append([selected_idx[nn_idx[0]],pcd2_idx])
        
        rv_ali = sorted(rv_ali,key=lambda x: x[0])
        inp["rv_alignment"] = np.array(rv_ali)

        print(f'ALI: {len(ali)} {len(rv_ali)} {idx}/{len(ALI_DATA)}')

        #print(ali)
        #print(inp["rv_alignment"])


import os
from Bio.PDB import Structure, Model, Chain
from Bio.PDB import PDBParser, MMCIFParser
from Bio.PDB.mmcifio import MMCIFIO


def combine_pdb_rechain(pdb_paths, output_path):
    """Combine multiple PDB/CIF files into a single complex with chains named starting from 0.

    Handles input files that may contain multiple chains each. Auto-detects file format
    based on extension (.pdb, .cif, .mmcif).

    Args:
        pdb_paths: List of paths to PDB or CIF files to combine
        output_path: Full path for output file (should end with .cif)
    """
    # Create output directory if needed
    os.makedirs(os.path.dirname(output_path), exist_ok=True)

    # Create new structure
    structure = Structure.Structure("combined_pdb")
    model = Model.Model(0)
    structure.add(model)

    # Create parsers for both formats
    pdb_parser = PDBParser(QUIET=True)
    cif_parser = MMCIFParser(QUIET=True)

    chain_counter = 0  # Keep track of chain IDs across all files

    for i, pdb_path in enumerate(pdb_paths):
        print(f"Processing file {i+1}/{len(pdb_paths)}: {pdb_path}")

        # Auto-detect file format based on extension
        file_ext = os.path.splitext(pdb_path)[1].lower()
        if file_ext in [".cif", ".mmcif"]:
            parser = cif_parser
            file_format = "CIF"
        elif file_ext == ".pdb":
            parser = pdb_parser
            file_format = "PDB"
        else:
            print(f"  Warning: Unknown extension {file_ext}, assuming PDB format")
            parser = pdb_parser
            file_format = "PDB (assumed)"

        print(f"  Detected format: {file_format}")

        # Parse the file
        struct = parser.get_structure(f"input_{i}", pdb_path)

        # Iterate through all chains in this structure
        for original_chain in struct[0].get_chains():
            print(f"  Processing chain {original_chain.id} -> new chain {chain_counter}")

            # Create new chain with sequential ID
            new_chain = Chain.Chain(str(chain_counter))
            model.add(new_chain)

            # Copy all residues from this chain
            for residue in original_chain:
                new_chain.add(residue.copy())

            chain_counter += 1

    print(f"Combined {chain_counter} chains from {len(pdb_paths)} files")

    # Write combined structure
    io = MMCIFIO()
    io.set_structure(structure)
    io.save(output_path)

    print(f"Output saved to: {output_path}")
    return output_path
