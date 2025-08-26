import argparse
import json
import os
from collections import OrderedDict
from ops.os_operation import mkdir
from time import perf_counter
from graph.build_ldp import build_ldp
import shutil


def init_save_path(origin_map_path):
    save_path = os.path.join(os.getcwd(), "Predict_Result")
    mkdir(save_path)
    map_name = os.path.split(origin_map_path)[1].replace(".mrc", "")
    map_name = map_name.replace(".map", "")
    map_name = map_name.replace("(", "").replace(")", "")
    save_path = os.path.join(save_path, map_name)
    mkdir(save_path)
    return save_path, map_name


def set_up_envrionment(
    gpu_id,
    map_path,
    output_path,
    contour,
):
    if gpu_id is not None:
        os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
        os.environ["CUDA_VISIBLE_DEVICES"] = gpu_id
    cur_map_path = os.path.abspath(map_path)
    if cur_map_path.endswith(".gz"):
        from ops.os_operation import unzip_gz

        cur_map_path = unzip_gz(cur_map_path)

    if output_path is None:
        save_path, map_name = init_save_path(cur_map_path)
    else:
        save_path = output_path
        map_name = "input_diffusion"  # to avoid server same name bugs
        mkdir(save_path)

    save_path = os.path.abspath(save_path)
    from data_processing.Unify_Map import Unify_Map

    cur_map_path = Unify_Map(
        cur_map_path, os.path.join(save_path, map_name + "_unified.mrc")
    )
    from data_processing.Resize_Map import Resize_Map

    cur_map_path = Resize_Map(cur_map_path, os.path.join(save_path, map_name + ".mrc"))
    if contour < 0:
        # change contour level to 0 and increase all the density
        from ops.map_utils import increase_map_density

        cur_map_path = increase_map_density(
            cur_map_path,
            os.path.join(save_path, map_name + "_increase.mrc"),
            contour,
        )
    from modeling.map_utils import segment_map

    new_map_path = os.path.join(save_path, map_name + "_segment.mrc")
    segment_map(cur_map_path, new_map_path, contour=0)
    return save_path, new_map_path


def diffusion_trace_map(save_path, cur_map_path, params):
    from predict.infer_diffusion import infer_diffem

    diffusion_dir = os.path.join(save_path, "infer_diffusion")
    diff_trace_map = infer_diffem(cur_map_path, diffusion_dir, params)
    print("Diffusion process finished! Traced map saved here %s" % diff_trace_map)

    # segment this difftrace map to save time
    from modeling.map_utils import segment_map

    diff_new_trace_map = os.path.join(save_path, "diffusion.mrc")
    segment_map(diff_trace_map, diff_new_trace_map, contour=0)
    return diff_new_trace_map


def run_diffusion_workflow(map_path, config_path=None, gpu_id=None, output_path=None, contour=0.0):
    """
    Wrapper function to run the diffusion workflow programmatically.
    
    Args:
        map_path (str): Path to input map file
        config_path (str, optional): Path to diffusion config file
        gpu_id (str, optional): GPU ID to use
        output_path (str, optional): Output directory
        contour (float): Contour level for input map
        
    Returns:
        str: Path to the generated LDP points directory
    """
    # Parse config if provided
    params = {
        'map': map_path,
        'gpu': gpu_id,
        'output': output_path,
        'contour': contour
    }
    
    if config_path is not None:
        # remove comments starting with '//'
        json_str = ""
        with open(config_path, "r") as f:
            for line in f:
                line = line.split("//")[0] + "\n"
                json_str += line
        opt = json.loads(json_str, object_pairs_hook=OrderedDict)
        
        for key in opt:
            params[key] = opt[key]

    save_path, cur_map_path = set_up_envrionment(
        gpu_id, map_path, output_path, contour
    )
    
    # Save current directory and change to script directory
    original_dir = os.getcwd()
    running_dir = os.path.dirname(os.path.abspath(__file__))
    os.chdir(running_dir)
    
    try:
        # Ensure model path is absolute
        if "model" in params and "path" in params["model"]:
            if not os.path.isabs(params["model"]["path"]):
                params["model"]["path"] = os.path.abspath(params["model"]["path"])

        # diffusion inference
        t1_start = perf_counter()
        diff_trace_map = diffusion_trace_map(save_path, cur_map_path, params)
        t1_stop = perf_counter()
        print("Elapsed time during diffusion: ", t1_stop - t1_start, "s")

        # generate ldp points
        ldp_path = os.path.join(save_path, "LDP")
        os.makedirs(ldp_path, exist_ok=True)
        build_ldp(diff_trace_map, ldp_path, params.get("LDP", {}))
        
        return ldp_path
        
    finally:
        # Restore original directory
        os.chdir(original_dir)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("-m", "--map", type=str, required=True, help="input map path")
    parser.add_argument(
        "--config",
        type=str,
        default=None,
        help="specifying the diffusion and ldp config path",
    )
    parser.add_argument(
        "-g", "--gpu", type=str, default="0", help="specify the gpu id to use"
    )
    parser.add_argument("-o", "--output", type=str, help="output directory")
    parser.add_argument(
        "-c",
        "--contour",
        type=float,
        default=0,
        help="contour level for input map, suggested 0.5*[author_contour]. (Float), Default value: 0.0",
    )
    args = parser.parse_args()
    
    # Handle config path
    if args.config is None:
        # Use default config relative to script directory
        script_dir = os.path.dirname(os.path.abspath(__file__))
        config_path = os.path.join(script_dir, 'config/diffusion.json')
    else:
        # Use user-specified config path (relative to working directory)
        config_path = args.config
    
    # Call the wrapper function
    run_diffusion_workflow(
        map_path=args.map,
        config_path=config_path,
        gpu_id=args.gpu,
        output_path=args.output,
        contour=args.contour
    )


if __name__ == "__main__":
    main()
