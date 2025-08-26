import glob
import os
import argparse
import string

def merge_pdb_files(files_path, output_path):
    pdb_files = sorted(glob.glob(os.path.join(files_path, "Filled_*")))
    
    if not pdb_files:
        print("No Filled_* files found. No output file created.")
        return
    
    chain_letters = string.ascii_uppercase
    
    output_file = os.path.join(output_path, "dmcloud.pdb")
    
    with open(output_file, 'w') as outfile:
        for file_index, pdb_file in enumerate(pdb_files):
            chain_letter = chain_letters[file_index % len(chain_letters)]
            
            with open(pdb_file, 'r') as infile:
                for line in infile:
                    if line.startswith(("ATOM", "HETATM")):
                        line = line[:21] + chain_letter + line[22:]
                    
                    if not line.startswith("END"):
                        outfile.write(line)
            
            outfile.write("END\n")
    
    print(f"Merged PDB saved as {output_file}")
    print(f"Processed {len(pdb_files)} files with chain letters: " +
          ", ".join([f"{chain_letters[i % len(chain_letters)]}" 
                    for i in range(len(pdb_files))]))

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Merge Filled_*.pdb into dmcloud.pdb")
    parser.add_argument("files_path", type=str, help="Path to the files")
    parser.add_argument("output_path", type=str, help="Path to the output")
    
    args = parser.parse_args()
    merge_pdb_files(args.files_path, args.output_path)
