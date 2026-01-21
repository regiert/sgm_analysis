# sgm_analysis_tools.py

import os
import h5py
import glob
import json

def summarize_data_directory(directory_path):
    """
    Summarizes all datasets found within the specified directory.
    It looks for .h5 files and attempts to extract relevant metadata.

    Args:
        directory_path (str): The path to the directory containing the datasets.

    Returns:
        list: A list of dictionaries, where each dictionary contains summary
              information for a single dataset.
    """
    summaries = []
    h5_files = glob.glob(os.path.join(directory_path, '**', '*.h5'), recursive=True)

    for h5_file_path in h5_files:
        try:
            with h5py.File(h5_file_path, 'r') as f:
                summary = {
                    "filename": os.path.basename(h5_file_path),
                    "path": h5_file_path,
                    "size_bytes": os.path.getsize(h5_file_path),
                    "scan_type": "unknown",
                    "date": "N/A",
                    "num_entries": "N/A",
                    "energy_range_eV": "N/A",
                    "spatial_resolution_um": "N/A",
                    "x_range_um": "N/A",
                    "y_range_um": "N/A",
                    "num_x_points": "N/A",
                    "num_y_points": "N/A"
                }

                # Attempt to extract date from filename (e.g., 2026-01-15_165308_stack_data.h5)
                try:
                    name_parts = os.path.basename(h5_file_path).split('_')
                    if len(name_parts) >= 2 and name_parts[0].replace('-', '').isdigit() and name_parts[1].isdigit():
                        summary['date'] = name_parts[0] + ' ' + name_parts[1]
                except Exception:
                    pass

                has_spatial_data = False
                has_energy_data = False

                if 'hexapod_waves' in f:
                    if 'x' in f['hexapod_waves'] and 'y' in f['hexapod_waves']:
                        x_data = f['hexapod_waves/x'][:]
                        y_data = f['hexapod_waves/y'][:]
                        if x_data.size > 0 and y_data.size > 0:
                            summary['num_x_points'] = len(set(x_data))
                            summary['num_y_points'] = len(set(y_data))
                            summary['x_range_um'] = (float(x_data.min()), float(x_data.max()))
                            summary['y_range_um'] = (float(y_data.min()), float(y_data.max()))
                            summary['num_entries'] = x_data.size
                            has_spatial_data = True

                            # Estimate spatial resolution if more than one point
                            if summary['num_x_points'] > 1:
                                dx = abs(sorted(list(set(x_data)))[1] - sorted(list(set(x_data)))[0])
                            else:
                                dx = 0
                            if summary['num_y_points'] > 1:
                                dy = abs(sorted(list(set(y_data)))[1] - sorted(list(set(y_data)))[0])
                            else:
                                dy = 0

                            if dx > 0 and dy > 0:
                                summary['spatial_resolution_um'] = (float(dx), float(dy))
                            elif dx > 0:
                                summary['spatial_resolution_um'] = float(dx)
                            elif dy > 0:
                                summary['spatial_resolution_um'] = float(dy)


                if 'map_data' in f and 'energy' in f['map_data']:
                    energy_data = f['map_data/energy'][:]
                    if energy_data.size > 0:
                        summary['energy_range_eV'] = (float(energy_data.min()), float(energy_data.max()))
                        if len(set(energy_data)) > 1:
                            has_energy_data = True
                        if summary['num_entries'] == "N/A":
                            summary['num_entries'] = energy_data.size


                # Determine scan type
                if has_spatial_data and has_energy_data:
                    summary['scan_type'] = 'stack'
                elif has_spatial_data:
                    summary['scan_type'] = 'map'
                elif has_energy_data:
                    summary['scan_type'] = 'absorption'
                else:
                    summary['scan_type'] = 'unknown'

                summaries.append(summary)
        except Exception as e:
            print(f"Error processing {h5_file_path}: {e}")
            continue
    return summaries

import matplotlib.pyplot as plt
import dask.array as da
import numpy as np
import ipywidgets as widgets
from IPython.display import display

# ... (rest of the file remains unchanged until view_map_dataset) ...

def view_map_dataset(h5_file_path):
    """
    Opens and displays a map dataset, providing interactive capabilities for
    emission energy ROI selection and spatial region spectrum viewing.

    Args:
        h5_file_path (str): The path to the HDF5 map file.
    """
    print(f"Loading map data from: {h5_file_path}")

    try:
        f = h5py.File(h5_file_path, 'r')

        x_coords = da.from_array(f['hexapod_waves/x'], chunks='auto')
        y_coords = da.from_array(f['hexapod_waves/y'], chunks='auto')
        
        unique_x = np.unique(x_coords.compute())
        unique_y = np.unique(y_coords.compute())
        num_x = len(unique_x)
        num_y = len(unique_y)

        # Attempt to find fluorescence data and emission energies
        fluo_data_dask = None
        emission_energies_dask = None
        
        candidate_fluo_paths = []
        for group_path in ['map_data', 'entry/instrument']:
            if group_path in f:
                for item_name in f[group_path].keys():
                    dataset_path = os.path.join(group_path, item_name)
                    if isinstance(f[dataset_path], h5py.Dataset):
                        if 'x_coord' not in item_name and 'y_coord' not in item_name and 'energy' not in item_name:
                            candidate_fluo_paths.append(dataset_path)

        if candidate_fluo_paths:
            fluo_data_path = candidate_fluo_paths[0]
            fluo_data_dask = da.from_array(f[fluo_data_path], chunks='auto')
            print(f"Using fluorescence data from: {fluo_data_path}")

            if 'map_data/energy' in f:
                emission_energies_dask = da.from_array(f['map_data/energy'], chunks='auto')
            elif 'entry/instrument/monochromator/energy' in f:
                 emission_energies_dask = da.from_array(f['entry/instrument/monochromator/energy'], chunks='auto')
            
        else:
            print("Could not locate a suitable fluorescence dataset in the HDF5 file.")
            f.close()
            return
        
        if fluo_data_dask is None:
            print("Fluorescence data not found.")
            f.close()
            return
        
        # --- Interactive Plotting Setup ---
        # Create a figure with two subplots: one for the map, one for the spectrum
        fig, (ax_map, ax_spectrum) = plt.subplots(1, 2, figsize=(14, 6))
        fig.suptitle(f"Interactive Map and Spectrum Viewer: {os.path.basename(h5_file_path)}")

        img_map = None # Placeholder for the imshow object on the map axis
        line_spectrum = None # Placeholder for the plot line on the spectrum axis

        # Store x and y coordinates for easy lookup
        x_coords_computed = x_coords.compute()
        y_coords_computed = y_coords.compute()

        # Store original fluo data for spectrum extraction
        original_fluo_data = fluo_data_dask.compute()
        original_emission_energies = emission_energies_dask.compute() if emission_energies_dask is not None else None


        def update_map(energy_min, energy_max):
            nonlocal img_map
            
            display_intensity_map = None

            if original_emission_energies is None:
                if original_fluo_data.ndim == 2:
                    display_intensity_map = original_fluo_data.sum(axis=1).reshape((num_y, num_x))
                elif original_fluo_data.ndim == 1:
                    display_intensity_map = original_fluo_data.reshape((num_y, num_x))
                else:
                    print("Unhandled fluo_data_dask dimensions for map display without energy filtering.")
                    return
            else:
                energy_mask = (original_emission_energies >= energy_min) & (original_emission_energies <= energy_max)
                
                if original_fluo_data.ndim == 3:
                    filtered_energy_data = original_fluo_data[:, :, energy_mask]
                    intensity_map_flat = filtered_energy_data.sum(axis=(1, 2))
                elif original_fluo_data.ndim == 2 and original_fluo_data.shape[1] == original_emission_energies.shape[0]:
                    filtered_energy_data = original_fluo_data[:, energy_mask]
                    intensity_map_flat = filtered_energy_data.sum(axis=1)
                else:
                    print("Fluorescence data shape not suitable for energy filtering with current assumptions.")
                    return

                display_intensity_map = intensity_map_flat.reshape((num_y, num_x))

            if img_map is None:
                img_map = ax_map.imshow(display_intensity_map, origin='lower', 
                                    extent=[unique_x.min(), unique_x.max(), unique_y.min(), unique_y.max()])
                fig.colorbar(img_map, ax=ax_map, label='Intensity')
                ax_map.set_xlabel('X (um)')
                ax_map.set_ylabel('Y (um)')
                ax_map.set_title(f"Map of {os.path.basename(h5_file_path)}")
            else:
                img_map.set_data(display_intensity_map)
                ax_map.set_title(f"Map of {os.path.basename(h5_file_path)} (Energy: {energy_min:.2f}-{energy_max:.2f} eV)")
            
            fig.canvas.draw_idle()


        def on_click(event):
            nonlocal line_spectrum
            if event.inaxes != ax_map:
                return

            clicked_x = event.xdata
            clicked_y = event.ydata

            distances = np.sqrt((x_coords_computed - clicked_x)**2 + (y_coords_computed - clicked_y)**2)
            closest_idx = np.argmin(distances)

            if original_fluo_data.ndim == 3:
                spectrum = original_fluo_data[closest_idx, :, :].sum(axis=0)
            elif original_fluo_data.ndim == 2 and original_emission_energies is not None:
                spectrum = original_fluo_data[closest_idx, :]
            else:
                print("Cannot extract spectrum from selected point with current fluo_data_dask shape.")
                return


            ax_spectrum.clear()
            if original_emission_energies is not None:
                ax_spectrum.plot(original_emission_energies, spectrum)
                ax_spectrum.set_xlabel('Emission Energy (eV)')
            else:
                ax_spectrum.plot(spectrum)
                ax_spectrum.set_xlabel('Channel/Bin Index')
            ax_spectrum.set_ylabel('Intensity')
            ax_spectrum.set_title(f"Spectrum at ({clicked_x:.2f}, {clicked_y:.2f}) um")
            ax_spectrum.grid(True)
            fig.canvas.draw_idle()


        fig.canvas.mpl_connect('button_press_event', on_click)

        if original_emission_energies is not None:
            min_e, max_e = original_emission_energies.min(), original_emission_energies.max()
            energy_slider = widgets.FloatRangeSlider(
                value=[min_e, max_e],
                min=min_e,
                max=max_e,
                step=(max_e - min_e) / 100,
                description='Energy Range (eV):',
                continuous_update=True,
                orientation='horizontal',
                readout=True,
                readout_format='.2f',
            )
            
            interactive_widget = widgets.interactive(update_map, energy_min=energy_slider, energy_max=energy_slider)
            display(interactive_widget)
            
            update_map(min_e, max_e)
        else:
            print("No emission energy data found to create an interactive energy range slider.")
            update_map(None, None)

        plt.tight_layout()
        plt.show()
        
        f.close()

    except Exception as e:
        print(f"Error processing {h5_file_path}: {e}")





def analyze_stack_dataset(h5_file_path):
    """
    Analyzes a stack dataset, providing interactive capabilities similar to view_map_dataset,
    plus displaying X-ray absorption spectra and dynamic excitation energy selection.

    Args:
        h5_file_path (str): The path to the HDF5 stack file.
    """
    print(f"Loading stack data from: {h5_file_path}")

    try:
        f = h5py.File(h5_file_path, 'r')

        x_coords = da.from_array(f['hexapod_waves/x'], chunks='auto')
        y_coords = da.from_array(f['hexapod_waves/y'], chunks='auto')
        
        unique_x = np.unique(x_coords.compute())
        unique_y = np.unique(y_coords.compute())
        num_x = len(unique_x)
        num_y = len(unique_y)

        # Attempt to find fluorescence data, emission energies, and excitation energies
        fluo_data_dask = None
        emission_energies_dask = None
        excitation_energies_dask = None # New for stack analysis
        
        candidate_fluo_paths = []
        for group_path in ['map_data', 'entry/instrument']:
            if group_path in f:
                for item_name in f[group_path].keys():
                    dataset_path = os.path.join(group_path, item_name)
                    if isinstance(f[dataset_path], h5py.Dataset):
                        if 'x_coord' not in item_name and 'y_coord' not in item_name and 'energy' not in item_name and 'detector' not in item_name:
                            candidate_fluo_paths.append(dataset_path)

        if candidate_fluo_paths:
            fluo_data_path = candidate_fluo_paths[0]
            fluo_data_dask = da.from_array(f[fluo_data_path], chunks='auto')
            print(f"Using fluorescence data from: {fluo_data_path}")

            if 'map_data/energy' in f:
                emission_energies_dask = da.from_array(f['map_data/energy'], chunks='auto')
            
            # Excitation energies are typically found in a different path for stacks
            if 'entry/instrument/monochromator/energy' in f:
                excitation_energies_dask = da.from_array(f['entry/instrument/monochromator/energy'], chunks='auto')
            elif 'energy' in f: # Fallback
                excitation_energies_dask = da.from_array(f['energy'], chunks='auto')
            
        else:
            print("Could not locate a suitable fluorescence dataset in the HDF5 file.")
            f.close()
            return
        
        if fluo_data_dask is None:
            print("Fluorescence data not found.")
            f.close()
            return
        
        if excitation_energies_dask is None:
            print("Excitation energies not found, cannot perform stack analysis.")
            f.close()
            return

        # --- Interactive Plotting Setup ---
        # Create a figure with three subplots: map, fluorescence spectrum, absorption spectrum
        fig, (ax_map, ax_fluo_spectrum, ax_abs_spectrum) = plt.subplots(1, 3, figsize=(20, 6))
        fig.suptitle(f"Interactive Stack Analyzer: {os.path.basename(h5_file_path)}")

        img_map = None 
        line_fluo_spectrum = None
        line_abs_spectrum = None

        x_coords_computed = x_coords.compute()
        y_coords_computed = y_coords.compute()

        original_fluo_data = fluo_data_dask.compute() # (num_excitation_energies, num_spatial_points, num_emission_energies, num_channels)
        original_emission_energies = emission_energies_dask.compute() if emission_energies_dask is not None else None
        original_excitation_energies = excitation_energies_dask.compute()
        
        # Reshape original_fluo_data to (num_excitation_energies, num_y, num_x, num_emission_energies, num_channels)
        # This assumes a specific order of data collection (e.g., excitation energy is outermost loop)
        # This reshaping is critical and might need adjustment based on actual data structure.
        
        # Assuming fluo_data is (excitation_points, spatial_points, emission_energies, channels)
        # Or (excitation_points * spatial_points, emission_energies, channels)
        
        # Let's assume (num_excitation_energies, num_spatial_points, num_emission_energies) for now.
        # If original_fluo_data is 3D and its first dimension matches excitation_energies
        
        # This part requires a very precise understanding of the data shape.
        # For a stack, typically the data is organized as (excitation_energy, Y, X, emission_energy) or (excitation_energy, point, emission_energy)
        # Or even (point, excitation_energy, emission_energy)
        
        # Let's assume original_fluo_data is (num_excitation_energies, num_spatial_points, num_emission_energies)
        # And spatial points are flattened (num_y * num_x)
        # fluo_data_reshaped = original_fluo_data.reshape(original_excitation_energies.shape[0], num_y, num_x, original_emission_energies.shape[0])
        
        # A safer approach for now is to slice by excitation energy on demand.
        
        def update_map(excitation_e_idx, emission_e_min, emission_e_max):
            nonlocal img_map
            
            current_excitation_energy = original_excitation_energies[excitation_e_idx]
            ax_map.set_title(f"Map at Excitation: {current_excitation_energy:.2f} eV")

            # Extract data for the current excitation energy slice
            # Assuming original_fluo_data is (num_excitation_energies, num_spatial_points, num_emission_energies, num_channels)
            # or (num_excitation_energies, num_spatial_points, num_emission_energies)
            
            # This is where the assumption about fluo_data_dask shape is critical
            # If fluo_data_dask is (num_excitation_energies, num_points, num_emission_energies)
            # current_fluo_slice = original_fluo_data[excitation_e_idx, :, :]
            
            # For this example, let's assume original_fluo_data is 3D
            # (num_spatial_points, num_emission_energies, num_excitation_energies) - if excitation is last
            # Or (num_excitation_energies, num_spatial_points, num_emission_energies) - if excitation is first
            
            # Let's assume the stack data is organized as:
            # (num_spatial_points, num_excitation_energies, num_emission_energies)
            
            # This is a key assumption that needs to be clarified by actual data structure.
            # For now, let's assume original_fluo_data is (total_points, total_energies) where total_energies = excitation_energies * emission_energies
            # This is getting very speculative. Let's make a more reasonable assumption:
            # original_fluo_data is (num_points, num_excitation_energies, num_emission_energies, num_channels)
            
            # To simplify, let's assume fluo_data_dask has an excitation energy axis as its first dimension
            # (num_excitation_energies, num_spatial_points, ...)
            
            if original_fluo_data.shape[0] == original_excitation_energies.shape[0]: # Excitation energy is first dimension
                fluo_slice_at_excitation = original_fluo_data[excitation_e_idx, :, :] # (num_spatial_points, num_emission_energies, num_channels) or (num_spatial_points, num_emission_energies)
                
                emission_mask = (original_emission_energies >= emission_e_min) & (original_emission_energies <= emission_e_max)
                
                if fluo_slice_at_excitation.ndim == 3: # (num_spatial_points, num_emission_energies, num_channels)
                    intensity_map_flat = fluo_slice_at_excitation[:, emission_mask, :].sum(axis=(1, 2))
                elif fluo_slice_at_excitation.ndim == 2: # (num_spatial_points, num_emission_energies)
                    intensity_map_flat = fluo_slice_at_excitation[:, emission_mask].sum(axis=1)
                else:
                    print("Unhandled fluo_data_dask dimensions for stack map display.")
                    return
                
                display_intensity_map = intensity_map_flat.reshape((num_y, num_x))
            else:
                print("Fluorescence data shape does not match excitation energy dimension for slicing.")
                return

            if img_map is None:
                img_map = ax_map.imshow(display_intensity_map, origin='lower', 
                                    extent=[unique_x.min(), unique_x.max(), unique_y.min(), unique_y.max()])
                fig.colorbar(img_map, ax=ax_map, label='Intensity')
                ax_map.set_xlabel('X (um)')
                ax_map.set_ylabel('Y (um)')
            else:
                img_map.set_data(display_intensity_map)
            
            fig.canvas.draw_idle()


        def on_click(event):
            nonlocal line_fluo_spectrum, line_abs_spectrum
            if event.inaxes != ax_map:
                return

            clicked_x = event.xdata
            clicked_y = event.ydata

            distances = np.sqrt((x_coords_computed - clicked_x)**2 + (y_coords_computed - clicked_y)**2)
            closest_idx = np.argmin(distances)

            # Extract Fluorescence Spectrum
            # Assuming original_fluo_data is (num_excitation_energies, num_spatial_points, num_emission_energies, num_channels)
            # We need the spectrum at all emission energies for the *current* excitation energy
            
            # This is where the assumption about fluo_data_dask shape is critical
            # If original_fluo_data is (num_excitation_energies, num_spatial_points, num_emission_energies, num_channels)
            
            # Get the fluorescence spectrum at the currently selected excitation energy
            current_excitation_e_idx = excitation_slider.value # Get current excitation energy index from slider
            fluo_data_at_point_at_excitation = original_fluo_data[current_excitation_e_idx, closest_idx, :, :].sum(axis=-1) # Sum over channels
            
            ax_fluo_spectrum.clear()
            if original_emission_energies is not None:
                ax_fluo_spectrum.plot(original_emission_energies, fluo_data_at_point_at_excitation)
                ax_fluo_spectrum.set_xlabel('Emission Energy (eV)')
            else:
                ax_fluo_spectrum.plot(fluo_data_at_point_at_excitation)
                ax_fluo_spectrum.set_xlabel('Channel/Bin Index')
            ax_fluo_spectrum.set_ylabel('Intensity')
            ax_fluo_spectrum.set_title(f"Fluorescence Spectrum at ({clicked_x:.2f}, {clicked_y:.2f}) um")
            ax_fluo_spectrum.grid(True)


            # Extract Absorption Spectrum
            # Integrate fluorescence over emission energies for this spatial point across ALL excitation energies
            # Assuming original_fluo_data is (num_excitation_energies, num_spatial_points, num_emission_energies, num_channels)
            
            abs_spectrum_data = original_fluo_data[:, closest_idx, :, :].sum(axis=(1, 2)) # Sum over emission energies and channels
            
            ax_abs_spectrum.clear()
            ax_abs_spectrum.plot(original_excitation_energies, abs_spectrum_data)
            ax_abs_spectrum.set_xlabel('Excitation Energy (eV)')
            ax_abs_spectrum.set_ylabel('Integrated Fluorescence Intensity')
            ax_abs_spectrum.set_title(f"Absorption Spectrum at ({clicked_x:.2f}, {clicked_y:.2f}) um")
            ax_abs_spectrum.grid(True)

            fig.canvas.draw_idle()


        fig.canvas.mpl_connect('button_press_event', on_click)

        # Set up widgets for excitation energy and emission energy filtering
        excitation_slider = widgets.IntSlider(
            value=0,
            min=0,
            max=len(original_excitation_energies) - 1,
            step=1,
            description='Excitation Index:',
            continuous_update=True,
            orientation='horizontal',
            readout=True,
            readout_format='d',
        )

        min_emission_e, max_emission_e = (original_emission_energies.min(), original_emission_energies.max()) if original_emission_energies is not None else (0,1)

        emission_energy_slider = widgets.FloatRangeSlider(
            value=[min_emission_e, max_emission_e],
            min=min_emission_e,
            max=max_emission_e,
            step=(max_emission_e - min_emission_e) / 100,
            description='Emission Range (eV):',
            continuous_update=True,
            orientation='horizontal',
            readout=True,
            readout_format='.2f',
        )
        
        interactive_widget = widgets.interactive(update_map, 
                                               excitation_e_idx=excitation_slider, 
                                               emission_e_min=emission_energy_slider, 
                                               emission_e_max=emission_energy_slider)
        display(interactive_widget)
        
        # Call update_map once for initial display
        update_map(excitation_slider.value, min_emission_e, max_emission_e)

        plt.tight_layout()
        plt.show()
        
        f.close()

    except Exception as e:
        print(f"Error processing {h5_file_path}: {e}")

if __name__ == '__main__':
    # Example usage for a Jupyter notebook context
    # This block will only run if the script is executed directly, not when imported.
    # In a notebook, you would import the function and call it directly.

    # Assuming the 'data' directory is in the same location as this script
    # For Jupyter, you might need to adjust the path
    data_dir = './data'
    print(f"Summarizing data in: {os.path.abspath(data_dir)}\n")

    summary_list = summarize_data_directory(data_dir)

    if summary_list:
        for item in summary_list:
            print(json.dumps(item, indent=2))
            print("-" * 30)

        # Example of how to call view_map_dataset
        map_file = None
        stack_file = None
        for item in summary_list:
            if item['scan_type'] == 'map':
                map_file = item['path']
            if item['scan_type'] == 'stack':
                stack_file = item['path']
            # Prioritize stack for viewing if both exist
            if stack_file:
                map_file = stack_file
                
        if map_file:
            print(f"\nAttempting to view map/stack dataset: {map_file}")
            # For demonstration, call view_map_dataset if it's a map, and analyze_stack_dataset if it's a stack
            if stack_file and 'stack' in map_file.lower(): # Basic check, refine if needed
                 analyze_stack_dataset(stack_file)
            else:
                 view_map_dataset(map_file)
        else:
            print("\nNo map or stack datasets found to view.")
    else:
        print("No HDF5 files found or processed.")
