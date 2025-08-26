#For Model building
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

from Bio.PDB import PDBParser,MMCIFParser, Superimposer
from Bio.PDB import Structure, Model, Chain,PDBIO
from Bio.PDB.mmcifio import MMCIFIO
from dataclasses import dataclass
from scipy.spatial import KDTree

def GenerateModelsWithFilling(sdata,tpt,ALI_DATA,OutPath,allow_distance=5.0,put_score=False):

    sdata = sorted(sdata,key=lambda sdata:sdata["mid"])
    ALI_DATA = sorted(ALI_DATA,key=lambda x: x["score"],reverse=True)

    tpt_tree = o3d.geometry.KDTreeFlann(tpt)

    for idx,inp in enumerate(ALI_DATA):
        ali = inp["alignment"]
        mid = inp["mid"] 
        dtbl = inp["dtbl"]
        LDDT = inp["dtbl"] #normalized lDDT
        rawLDDT = inp["rawLDDT"] #count of lDDT
        pcd1 = o3d.geometry.PointCloud()
        xs = sdata[mid]["coords"] #Original Coords
        #s_tree = sdata[mid]["tree"]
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
        s_tree = o3d.geometry.KDTreeFlann(pcd1)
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
        
        s_tree = o3d.geometry.KDTreeFlann(pcd3)
        
        original_aligned_index_s = np.unique(ali[:,0])
        aligned_index_s = []
        
        for pcd3_idx,point in enumerate(pcd3.points):
            [k,nn_idx,d] = s_tree.search_radius_vector_3d(point,allow_distance)
            print(f"{pcd3_idx},{nn_idx}")
            inter_idx = np.intersect1d(original_aligned_index_s,np.array(nn_idx))
            if len(inter_idx)>0:
                #print(f"USE{pcd3_idx}")
                aligned_index_s.append(pcd3_idx)
        
        #cid = 'A' 
        new_structure=Structure.Structure('new_structure')
        new_model = Model.Model(0)
        new_structure.add(new_model)

        #aligned_index_s = np.unique(ali[:,0])
        print(f'mid:{mid} source: {len(aligned_index_s)}')

        selected_residues = [source_residues[res] for res in aligned_index_s]

        unique_residues = []
        [unique_residues.append(item) for item in selected_residues if item not in unique_residues]
        
        print(f'RMSD= {rmse} SCORE= {inp["score"]} LEN= {len(unique_residues)}')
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
        io.save(f'{OutPath}/Filled_{idx}_{mid}_{inp["score"]}_{inp["eps"]}_{inp["samples"]}.pdb')
        #io.save(f'{OutPath}/Filled_{idx}_{mid}_{inp["comb_score"]}_{inp["eps"]}_{inp["samples"]}.pdb')
        #io = MMCIFIO()
        #io.set_structure(new_structure)
        #io.save(f'{OutPath}/Fit_{idx}_{mid}.cif')

    return 0


def GenerateModelsWithScoresNomove(sdata,tpt,ALI_DATA,OutPath
                                   ,window=0):

    sdata = sorted(sdata,key=lambda sdata:sdata["mid"])
    ALI_DATA = sorted(ALI_DATA,key=lambda x: x["score"],reverse=True)

    tpt_tree = o3d.geometry.KDTreeFlann(tpt)

    for idx,inp in enumerate(ALI_DATA):
        ali = inp["alignment"]
        mid = inp["mid"] 
        dtbl = inp["dtbl"]
        LDDT = inp["dtbl"] #normalized lDDT
        rawLDDT = inp["rawLDDT"] #count of lDDT
        pcd1 = o3d.geometry.PointCloud()
        xs = sdata[mid]["coords"] #Original Coords
        #s_tree = sdata[mid]["tree"]
        source_residues = sdata[mid]["residues"]

        if True:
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
        #cid = 'A' 
        new_structure=Structure.Structure('new_structure')
        new_model = Model.Model(0)
        new_structure.add(new_model)

        #aligned_index_s = np.unique(ali[:,0])
        print(f'mid:{mid} source: {len(source_residues)}')

        selected_residues = source_residues

        unique_residues = []
        [unique_residues.append(item) for item in selected_residues if item not in unique_residues]
        
        print(f'RMSD= {0.00} SCORE= {inp["score"]} LEN= {len(unique_residues)}')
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
        io.save(f'{OutPath}/Scored_{idx}_{mid}_{inp["score"]}_{inp["eps"]}_{inp["samples"]}.pdb')

        residues=[]
        for model in new_structure:
            for chain in model:
                for residue in chain:
                    if "CA" in residue:
                        residues.append((residue,residue.id[1]))
        #compute ave
        new_b_list=[]
        for i,(residue,res_id) in enumerate(residues):
            neighbors=[]
            for j in range(max(0,i-window,min(len(residues),i+window+1))):
                neighbor_res,neighbor_id = residues[j]
                if abs(neighbor_id - res_id)<=window:
                    neighbors.append(neighbor_res)
            #ave b-factor
            b_factors = [res["CA"].get_bfactor() for res in neighbors]
            print(b_factors)
            ave_b = sum(b_factors)/len(b_factors)
            new_b_list.append(ave_b)

        for (residue,res_id),ave_b in zip(residues,new_b_list):
            for atom in residue:
                atom.bfactor = ave_b
        io = PDBIO()
        io.set_structure(new_structure)
        io.save(f'{OutPath}/Scored_{idx}_{mid}_{inp["score"]}_{inp["eps"]}_{inp["samples"]}_w{window}.pdb')

    return 0