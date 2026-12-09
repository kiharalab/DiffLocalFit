import argparse
import numpy as np
from sklearn.cluster import DBSCAN
from sklearn import datasets
from collections import Counter
import open3d as o3d
import os
import string
import glob
import random
import sys

from Bio.PDB import PDBParser,MMCIFParser, Superimposer
from Bio.PDB import Structure, Model, Chain,PDBIO
from Bio.PDB.mmcifio import MMCIFIO
from dataclasses import dataclass
from scipy.spatial import KDTree

from util import *

import importlib
import util
import build
import pickle
importlib.reload(util)

from pulp import *
from pulp.apis import PULP_CBC_CMD
from ortools.linear_solver import pywraplp
from ortools.sat.python import cp_model

# Import diffusion functionality
from diffusion import run_diffusion_workflow

def get_args(): 
    parser = argparse.ArgumentParser(formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument("--Source",type=str,dest='SOURCE',default='',required=True,help="Protein structures in PDB or CIF format. For multiple files, split filenames by comma or use pattern like DATA/*.pdb.")
    parser.add_argument("--Target", type=str,dest='TARGET', default='',required=True,help="LDP points in CIF format, or MRC/MAP file (diffusion will be run automatically to generate LDP points).")
    parser.add_argument('--OutPath', type=str, dest='OutPath', default='./FitModels/', help='Final Outpt Dir (Def=./FitModels)')
    parser.add_argument('--ransac_dcut', type=float, dest='ransac_dcut', default=3.0, help='Corresponding Distance CutOff for RANSAC')
    parser.add_argument('--icp_dcut', type=float, dest='icp_dcut', default=3.0, help='Corresponding Distance CutOff for ICP')
    parser.add_argument('--clash_dist', type=float, dest='clash_dist', default=2.0, help='Clash definition def=2.0')
    parser.add_argument('--n_ransac_iter', type=int, dest='n_ransac_iter', default=2000000, help='# of ransac iterations')
    parser.add_argument('--n_iter', type=int, dest='n_iter', default=1, help='# of iterations')
    parser.add_argument('--MinClstSize', type=int, dest='MinClstSize', default=200, help='Minimum Size of fitting')
    parser.add_argument('--LocalRadius', type=float, dest='LocalRadius', default=8.0, help='Local Radius of FPFH')
    parser.add_argument('--LocalNN', type=int, dest='LocalNN', default=5, help='NN of FPFH')
    parser.add_argument('--LocalSegment', type=int, dest='LocalSegment', default=100, help='Size of the local segment for RANSAC')
    parser.add_argument('--LocalSegmentDistance', type=int, dest='LocalSegmentDistance', default=15.0, help='Radius of the local segment for RANSAC')
    parser.add_argument('--MinSim', type=float, dest='MinSim', default=50.0, help='Minimum Similarity of FPFH')
    parser.add_argument('--Alpha', type=float, dest='alpha', default=1.0, help='DBSCAN weight = exp(-alpha*deviation)')
    parser.add_argument('--AveLDDT_cut', type=float, dest='AveLDDT_cut', default=0.4, help='Average LDDT cutoff def=0.4')
    parser.add_argument('--NrRate', type=float, dest='NrRate', default=0.95, help='Non-redundant ratio of models (A&B)/(AorB)>X def=0.95')
    parser.add_argument('--DownsampleSpace', type=float, dest='DSspace', default=10.0, help='Sampling Space for Local fitting')
    parser.add_argument('--FillGaps', type=float, dest='Dfill', default=5.0, help='Fill Gaps within X ang from aligned positions')
    parser.add_argument('--Threads', type=int, dest='n_threads', default=8, help='Maximum Number of Threads in CP')
    parser.add_argument('--CPtime', type=int, dest='CPtime', default=600, help='Maximum CP computing (sec)')
    parser.add_argument('--CPpen', type=int, dest='CPpen', default=1400, help='Penalty for conflict models (def=1400)')
    parser.add_argument('--pLDDT', type=float, dest='pLDDT', default=50.0, help='pLDDT filtering def=50.0. If the value is negative, it use all points. And set 100 to all points')
    parser.add_argument('--DomEps', type=float, dest='DomEps', default=5.0, help='Domain Splitting-eps def=5.0')
    parser.add_argument('--DomSamples', type=int, dest='DomSamples', default=5, help='Domain Splitting-samples def=5')
    parser.add_argument('--SaveTemp', type=bool, dest='SaveTemp', default=False, help='Save Temp Files def=False')
    parser.add_argument('--pkl', type=str, dest='pklfile_path', default='', help='Resume computation from the pkl file of fitting.')
    parser.add_argument('--cp_pkl', type=str, dest='cp_pklfile_path', default='', help='Resume computation for CP part.')
    parser.add_argument('--cp_size', type=int, dest='cp_size', default=2000, help='Number of Models/iteration def=2000')
    #parser.add_argument('--CaMode', type=bool, dest='CaMode', default=False, help='Use Only Calpha Atoms For RANSAC. def=False')
    parser.add_argument('--ScoreMode', type=bool, dest='ScoreMode', default=False, help='Scoring Mode for the given model def=False')
    parser.add_argument('--ScoreWindow', type=int, dest='ScoreWindow', default=0, help='Window Size of the score +-N. def=0 (only that residue)')
    
    # Diffusion-related arguments (for map files)
    parser.add_argument('--diffusion_config', type=str, dest='diffusion_config', default=None, help='Config file for diffusion parameters (default: config/diffusion.json)')
    parser.add_argument('--diffusion_gpu', type=str, dest='diffusion_gpu', default="0", help='GPU ID for diffusion (when target is mrc/map file)')
    parser.add_argument('--contour', type=float, dest='contour', default=0.0, help='Contour level for input map (when target is mrc/map file)')

    args = parser.parse_args()
    return args


def main():
    args = get_args()
    
    #output dir
    OutPath = args.OutPath
    DiffusionOutPath = f'{OutPath}/Diffusion'
    ModelsOutPath=f'{OutPath}/Models'
    SelectedOutPath=f'{OutPath}/Selected'
    DomainsOutPath=f'{OutPath}/Domains'
    
    if os.path.exists(OutPath):
       print(f'There is {OutPath}. Please use different OutPath Name')
       return
    if not os.path.exists(OutPath):
        os.makedirs(OutPath)
        os.makedirs(ModelsOutPath)
        os.makedirs(DomainsOutPath)
        os.makedirs(SelectedOutPath)
    
    # Check if target is a map file (.mrc or .map) and run diffusion automatically
    if args.TARGET.lower().endswith('.mrc') or args.TARGET.lower().endswith('.map'):
        print(f"Detected map file as target: {args.TARGET}")
        print("Running diffusion workflow to generate LDP points...")
        
        # Handle diffusion config path
        if args.diffusion_config is None:
            # Use default config relative to script directory
            script_dir = os.path.dirname(os.path.abspath(__file__))
            config_path = os.path.join(script_dir, 'config/diffusion.json')
        else:
            # Use user-specified config path (relative to working directory)
            config_path = args.diffusion_config
        
        if not os.path.exists(config_path):
            print(f"Error: Diffusion config file not found: {config_path}")
            if args.diffusion_config is None:
                print(f"Default config is expected at: config/diffusion.json (relative to DiffLocalFit.py)")
            else:
                print(f"Make sure the config file exists at the specified path.")
            return
        
        # Validate that the target map file exists
        if not os.path.exists(args.TARGET):
            print(f"Error: Target map file not found: {args.TARGET}")
            return
        
        # Create OutPath directory if it doesn't exist (since we need it for diffusion output)
        if not os.path.exists(args.OutPath):
            os.makedirs(args.OutPath)
        
        ldp_path = run_diffusion_workflow(
            map_path=args.TARGET,
            config_path=config_path,
            gpu_id=args.diffusion_gpu,
            output_path=DiffusionOutPath,
            contour=args.contour
        )
        print(f"Diffusion completed. LDP points generated at: {ldp_path}")
        
        # Use the generated LDP points as the new target
        # The build_ldp function generates a file named "chain_LDPdens.cif"
        ldp_cif_file = os.path.join(ldp_path, "chain_LDPdens.cif")
        if os.path.exists(ldp_cif_file):
            args.TARGET = ldp_cif_file
            print(f"Using generated LDP file as target: {args.TARGET}")
        else:
            print(f"Error: Expected LDP file {ldp_cif_file} not found. Diffusion may have failed.")
            return
    
    #parameters
    pdb1_path=args.SOURCE
    pdb2_path=args.TARGET

    radius = args.LocalRadius

    #Scoring Mode
    if args.ScoreMode:
        args.pLDDT = -1.0
        #Ignore DBSCAN
        args.DomSamles=0.001
        args.DomEps=10000.00

    #load PDB and CIF files
    combined_structure = util.LoadSourceFiles(pdb1_path)
    #Compute Domain Models
    source_data = util.comp_source_data_domains(combined_structure,
                                        radius=radius,ca_mode=False,
                                        pLDDT=args.pLDDT,
                                        dbscan_eps=args.DomEps,
                                        dbscan_samples=args.DomSamples) #Backbone mode

    #Save
    util.SaveDomainModels(source_data,DomainsOutPath)
    
    for i in range(len(source_data)):
        print(f'#SOURCE{source_data[i]["mid"]}: {len(source_data[i]["coords"])} positions')

    target_data = util.LoadLDPfile(pdb2_path, downsample_size=1.5,
                            radius=radius, search_voxel_size=args.DSspace,
                            clash_dist=args.clash_dist,
                            local_segment_distance=args.LocalSegmentDistance)
    tpt = target_data["points"]
    tft = target_data["features"]
    downsampled_tpt = target_data["downsampled_points"]

    kdtree = target_data['tree']
    #o3d.geometry.KDTreeFlann(target_data['points'])
    #segmented region
    for ds_idx in range(len(target_data['downsampled_points'].points)):
        center_point = target_data['downsampled_points'].points[ds_idx]
        if not args.ScoreMode:
            print(f'#IDX{ds_idx:4d}/{len(target_data["downsampled_points"].points):4d}')
        idx = target_data['segment_idx_list'][ds_idx]
        #k, idx, _ = kdtree.search_knn_vector_3d(center_point,args.LocalSegment)
        #k, idx, _ = kdtree.search_radius_vector_3d(center_point,args.LocalSegmentDistance)
        #idx=sorted(idx)
        seg_tpt = target_data['points'].select_by_index(idx)
        
        outlines=''
        for idx,cd in enumerate(seg_tpt.points):
            outlines +='ATOM{:7d}  CA {:4} {:1}{:4d}'.format(idx+1,idx+1,'A',idx+1)
            outlines +='    {:8.3f}{:8.3f}{:8.3f}  1.00{:6.2f}\n'.format(cd[0],cd[1],cd[2],1.0)
        filename=f'{DomainsOutPath}/Seg_{ds_idx}.pdb'
        if args.SaveTemp:
            with open(filename,'w') as out:
                out.write(outlines)

    outlines=''
    for idx,cd in enumerate(target_data['downsampled_points'].points):
        outlines +='ATOM{:7d}  CA {:4} {:1}{:4d}'.format(idx+1,idx+1,'A',idx+1)
        outlines +='    {:8.3f}{:8.3f}{:8.3f}  1.00{:6.2f}\n'.format(cd[0],cd[1],cd[2],1.0) 
    filename=f'{DomainsOutPath}/Cen.pdb'
    if args.SaveTemp:
        with open(filename,'w') as out:
            out.write(outlines)

    #papameters
    ransac_dcut = args.ransac_dcut
    icp_dcut    = args.icp_dcut
    size_seg = args.LocalSegment
    n_iter = args.n_iter
    n_ransac_iter = args.n_ransac_iter
    Nnn = args.LocalNN
    
    ALI_DATA=[]
    NEW_ALI = []

    
    #use_index=np.array([i for i in range(len(tpt.points))])

    for iter in range(n_iter):
        if args.ScoreMode:
            continue
        if os.path.exists(args.pklfile_path):
            continue
        if os.path.exists(args.cp_pklfile_path):
            continue
        #segmented region
        for ds_idx,center_point in enumerate(downsampled_tpt.points):
            #if ds_idx != 89:
            #    continue
            print(f'#IDX{ds_idx:4d}/{len(downsampled_tpt.points):4d}')
            #Each input PDB file
            for source_inp in source_data: #for each domain in the AF2 models

                spt = source_inp["points"]
                sft = source_inp["features"]
                stree = source_inp["feature_tree"]
                mid = source_inp["mid"]

                size_spt=len(spt.points) #Model Size
                #ignore too small models
                if size_spt < args.MinClstSize:
                    continue

                #Distance based
                idx = target_data['segment_idx_list'][ds_idx]

                seg_tpt = tpt.select_by_index(idx)
                seg_tft = o3d.pipelines.registration.Feature()
                seg_tft.data = tft.data[:,idx]

                if len(seg_tpt.points)<3:
                    continue

                #Original
                result_ransac = util.execute_ransac_corr(spt,sft,seg_tpt,seg_tft,
                                                    nn=Nnn,
                                                    max_iteration=n_ransac_iter,
                                                    distance_threshold=ransac_dcut)
                
                aligned_seg_tpt=np.array(result_ransac.correspondence_set)
                aligned_seg_tpt=np.unique(aligned_seg_tpt[:,1])
                #print(f'DOM{mid}:{result_ransac.fitness} {len(aligned_seg_tpt)}/{len(seg_tpt.points)}')

                #refine by ICP with ALL tpt and spt
                transformed_spt = spt.transform(result_ransac.transformation)
                #3A ICP
                init = np.eye(4)
                result_icp = o3d.pipelines.registration.registration_icp(
                    transformed_spt, tpt, icp_dcut, init,
                    o3d.pipelines.registration.TransformationEstimationPointToPoint(),
                    o3d.pipelines.registration.ICPConvergenceCriteria(max_iteration=100)
                )

                ali=np.array(result_icp.correspondence_set)
                new_ali = [[x,y] for x,y in ali]
                new_ali = sorted(new_ali,key=lambda x: x[0])
                #print(len(new_ali))
                
                NEW_ALI = {"alignment":new_ali,"mid":mid,"seg":ds_idx}
                print(f'DOM{mid}:{result_icp.fitness} {len(result_icp.correspondence_set)}')
                ALI_DATA.append(NEW_ALI)
    
    #Scoring
    if args.ScoreMode:
        for source_inp in source_data:
            spt = source_inp["points"]
            sft = source_inp["features"]
            stree = source_inp["feature_tree"]
            mid = source_inp["mid"]

            #3A ICP
            init = np.eye(4)
            result_icp = o3d.pipelines.registration.registration_icp(
                    spt, tpt, icp_dcut, init,
                    o3d.pipelines.registration.TransformationEstimationPointToPoint(),
                    o3d.pipelines.registration.ICPConvergenceCriteria(max_iteration=0)
                )
            print(result_icp.transformation)
            ali=np.array(result_icp.correspondence_set)
            new_ali = [[x,y] for x,y in ali]
            new_ali = sorted(new_ali,key=lambda x: x[0])
                #a["eps"]=eps
                #a["samples"]=samples
                #a["seg"]=seg_id
            NEW_ALI = {"alignment":new_ali,"mid":mid,"seg":ds_idx,"eps":0,"samples":0}
            print(f'DOM{mid}:{result_icp.fitness} {len(result_icp.correspondence_set)}')
            ALI_DATA.append(NEW_ALI)
           
    #Loading
    if os.path.exists(args.cp_pklfile_path):
        print(f"Use {args.cp_pklfile_path}")
    else:
        if args.pklfile_path=="" or not os.path.exists(args.pklfile_path):         
            #save ALI_DATA
            with open(f'{OutPath}/all_alignments.pkl','wb') as f:
                pickle.dump(ALI_DATA,f)
        else:
            with open(args.pklfile_path,'rb') as f:
                ALI_DATA = pickle.load(f)
        util.ScoringModelsLDDT(source_data,target_data,ALI_DATA)


    #util.ScoringModels(source_data,tpt,ALI_DATA)
    CLST_DATA=[]

    alpha=args.alpha   #w = exp(-alpha*dist)
    L = len(ALI_DATA)
    tabu_per_eps=[]
    for eps in [6.0,5.0,4.0]:
        if args.ScoreMode:
            continue
        if os.path.exists(args.cp_pklfile_path):
            continue
        tabu_per_sample=[]
        for samples in [3,4,5]:
            print(f'#eps:{eps} Nsamples:{samples}')
            dbscan = DBSCAN(eps=eps, min_samples=samples)


            for idx, d in enumerate(ALI_DATA):
                if idx in tabu_per_sample:
                    continue
                if idx in tabu_per_eps:
                    continue
                #domain model
                mid=d["mid"]
                seg_id = d["seg"]
                #print(f"Domain{mid}")
                source_domain = source_data[mid]
                #print(source_data[mid]["mid"],mid)
                Lspt = len(source_domain["coords"])

                size_cut = args.MinClstSize
                if Lspt < size_cut:
                    size_cut = Lspt
                #For LDDT use the local score directly
                #Use dtbl for weights
                NEW_ALI = util.get_alignment_by_dbscan_modelbase(source_data,dbscan,d,alpha,size_cut)
                if len(NEW_ALI)==0:
                    tabu_per_sample.append(idx)
                    if samples == 3:
                        tabu_per_eps.append(idx)
                    continue
                for a in NEW_ALI:
                    a["eps"]=eps
                    a["samples"]=samples
                    a["seg"]=seg_id
                    #print(a["ave_score"])
                CLST_DATA.extend(NEW_ALI)
                print(f"#DBSCAN:eps={eps} samples={samples} {idx}/{L} Total:{len(CLST_DATA)}")
            #Filtering
            CLST_DATA = [x for x in CLST_DATA if x["tmp_ave_score"] >= args.AveLDDT_cut]
    uniq_ALI_DATA = util.nr_alidata(CLST_DATA)

    if not os.path.exists(args.cp_pklfile_path) and not args.ScoreMode:
        print(f'N:{len(uniq_ALI_DATA)}')
        #use tmp_ave_score
        NR_ALI_DATA = util.nr_alidata_ca(source_data,uniq_ALI_DATA,NR=args.NrRate)
        util.ScoringModelsLDDT(source_data,target_data,NR_ALI_DATA)
        #Filter by average score
        filtered_ALI_DATA = [x for x in NR_ALI_DATA if x["ave_score"] >= args.AveLDDT_cut]
        print(f"Size:{len(filtered_ALI_DATA)}")
        with open(f'{OutPath}/filtered_alignments.pkl','wb') as f:
            pickle.dump(filtered_ALI_DATA,f)
        util.GenerateModels(source_data,tpt,filtered_ALI_DATA,ModelsOutPath,3)


    if os.path.exists(args.cp_pklfile_path):
        with open(args.cp_pklfile_path,'rb') as f:
            filtered_ALI_DATA = pickle.load(f)
            print(f'cp_pkl Size: {len(filtered_ALI_DATA)}')
            #sort
    if args.ScoreMode:
        filtered_ALI_DATA = ALI_DATA
    filtered_ALI_DATA = sorted(filtered_ALI_DATA,key=lambda x: x["score"],reverse=True)
    print(f"Top10 Scores:")
    for a in filtered_ALI_DATA[:10]:
        print(a["score"])

    

    cp_size = args.cp_size
    CPpen = args.CPpen
    print(f'Penalties:{CPpen}')
    #model = cp_model.CpModel()
    
    #Split filtered_ALI_DATA
    sp_DATA=[]
    if len(filtered_ALI_DATA)<=cp_size:
        sp_DATA.append(filtered_ALI_DATA)
    else:
        sp_DATA = [filtered_ALI_DATA[i:i+cp_size] for i in range(0,len(filtered_ALI_DATA),cp_size)]

    SELECTED_ALI=[]
    for rnd,spl in enumerate(sp_DATA):
        if args.ScoreMode:
            continue
        model = cp_model.CpModel()
        spl = spl + SELECTED_ALI
        print(f'Round {rnd+1}/{len(sp_DATA)} Size={len(spl)}')
    
        tabu_list, pair_list=util.CombineModels(source_data,target_data,spl,Kpen=CPpen)


        x = []
        objective_terms = []
        Nali=len(spl)

        for i in range(Nali):
            x.append(model.NewBoolVar(f'x[{i}]'))

        p=[model.NewBoolVar(f'p[{i}]') for i in range(len(pair_list))]


        for idx,ali in enumerate(spl):
            objective_terms.append(ali["score"] * x[idx]) #Sum of Raw Scores
        for idx,pen in enumerate(pair_list):
            objective_terms.append(-CPpen*p[idx]*pen['Nconf'])

        model.Maximize(sum(objective_terms))
        solver = cp_model.CpSolver()

        solver.parameters.max_time_in_seconds = args.CPtime
        solver.parameters.num_search_workers = args.n_threads
        solver.parameters.log_search_progress = True

        results=[]
        #tabu list
        for idx,i in enumerate(tabu_list):
            model.Add((x[i['idx1']] + x[i['idx2']] <= 1))

        for idx,i in enumerate(pair_list):
            #print(idx,i)
            model.Add((x[i['idx1']] + x[i['idx2']] == 2)).OnlyEnforceIf(p[idx])
            model.Add(x[i['idx1']] + x[i['idx2']] <= 1).OnlyEnforceIf(p[idx].Not())
        print("***SETUP DONE**")

        solution_printer = cp_model.ObjectiveSolutionPrinter()
        status = solver.SolveWithSolutionCallback(model, solution_printer)
        if status == pywraplp.Solver.OPTIMAL or pywraplp.Solver.FEASIBLE:
            for i in range(Nali):
                if solver.BooleanValue(x[i]):
                    #print(i,'ID=',i) #order->ID
                    results.append(i)
        print(results)


        SELECTED_ALI=[i for idx,i in enumerate(spl) if idx in results]
    
    if args.ScoreMode:
        SELECTED_ALI=filtered_ALI_DATA
        build.GenerateModelsWithScoresNomove(source_data,tpt,SELECTED_ALI,SelectedOutPath
                            ,window=args.ScoreWindow)
    else:
        #Put Scores to the model only aligned regions
        util.GenerateModels(source_data,tpt,SELECTED_ALI,SelectedOutPath,3,put_score=True)
        with open(f'{OutPath}/selected_alignment.pkl','wb') as f:
            pickle.dump(SELECTED_ALI,f)

        #print(SELECTED_ALI)
        #Put scores to the mdoel
        build.GenerateModelsWithFilling(source_data,tpt,SELECTED_ALI,SelectedOutPath,
                                    allow_distance=args.Dfill,put_score=True)


if __name__ == '__main__':
    main()
