import glob
import os
import argparse
import string

def merge_pdb_files(files_path, output_path):
    pdb_files = sorted(glob.glob(os.path.join(files_path, "Filled_*")))

    if not pdb_files:
        print("No Filled_* files found. No output file created.")
        return

    global_chain = 'A'
    output_file = os.path.join(output_path, "dmcloud.pdb")

    with open(output_file, 'w') as outfile:
        for file_index, pdb_file in enumerate(pdb_files):
            temp_chain = 'A'
            file_had_atoms = False
            with open(pdb_file, 'r') as infile:
                for line in infile:
                    if line.startswith(("ATOM", "HETATM")):
                        file_had_atoms = True
                        current_chain = line[21]
                        # this supports multi chain in a single pdb file 
                        if current_chain != temp_chain:
                            outfile.write("TER\n")
                            temp_chain = current_chain
                            global_chain = chr(ord(global_chain) + 1)
                        
                        line = line[:21] + global_chain + line[22:]
                        outfile.write(line)

            if file_had_atoms:
                outfile.write("TER\n")
            
            global_chain = chr(ord(global_chain) + 1)
            
        outfile.write("END\n")

    print(f"Merged PDB saved as {output_file}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Merge Filled_*.pdb into dmcloud.pdb with TER and END records.")
    parser.add_argument("files_path", type=str, help="Path to the directory containing Filled_*.pdb files.")
    parser.add_argument("output_path", type=str, help="Path to the directory where dmcloud.pdb will be saved.")

    args = parser.parse_args()
    merge_pdb_files(args.files_path, args.output_path)

