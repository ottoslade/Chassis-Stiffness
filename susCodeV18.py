import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# from mpl_toolkits.mplot3d import Axes3D  # Remove unused 3D import


# Constants
g = 9.81  # m/s² gravitational acceleration (changed from ft/s²)
tire_mu = 1.4  # tire friction coefficient ######################################################################### KAELEA
mm_to_m = 0.001  # mm to meters conversion factor


# File paths - must exist and be valid
load_cases_file = r"C:\Users\mjn20\Documents\FSAE\Chasis Stiffness\load_cases1.csv"
rear_points_file = r"C:\Users\mjn20\Documents\FSAE\Chasis Stiffness\sus_points_rear.csv"
front_points_file = (
    r"C:\Users\mjn20\Documents\FSAE\Chasis Stiffness\sus_points_front.csv"
)

# ^For anyone else running - will also need to change export directories in graph exports


# Loading SUS DATA


# Load and clean load cases
def load_and_validate_data():
    """Load all required data files with strict validation"""
    try:
        # Load cases
        load_cases = pd.read_csv(load_cases_file)
        required_columns = ["Lat G", "Long G"]

        # Validate columns exist
        for col in required_columns:
            if col not in load_cases.columns:
                raise ValueError(
                    f"Required column '{col}' not found in load cases file"
                )

        # Convert to numeric and remove invalid rows
        load_cases["Lat G"] = pd.to_numeric(load_cases["Lat G"], errors="coerce")
        load_cases["Long G"] = pd.to_numeric(load_cases["Long G"], errors="coerce")
        load_cases = load_cases.dropna(subset=required_columns)

        if load_cases.empty:
            raise ValueError("No valid load cases found after cleaning")

        return load_cases

    except FileNotFoundError:
        raise ValueError(f"Load cases file not found: {load_cases_file}")
    except Exception as e:
        raise ValueError(f"Error loading load cases: {str(e)}")


def load_suspension_geometry(points_file, suspension_type):
    """Load suspension geometry with strict validation - NO FALLBACKS"""
    try:
        with open(points_file, "r") as file:
            lines = file.readlines()
    except FileNotFoundError:
        raise ValueError(f"Suspension points file not found: {points_file}")
    except Exception as e:
        raise ValueError(f"Error reading {suspension_type} points file: {str(e)}")

    # Required data structures
    inboard_points = {}
    outboard_points = {}
    tire_contact = None
    moment_center = None

    current_section = None

    for line_num, line in enumerate(lines, 1):
        line = line.strip()
        if not line:
            continue

        parts = line.split(",")

        # Section headers
        if "Inboard" in line and len(parts) == 4:
            current_section = "inboard"
            continue
        elif "Outboard" in line and len(parts) == 4:
            current_section = "outboard"
            continue
        elif "Tire contact" in line and len(parts) == 4:
            current_section = "tire_contact"
            continue
        elif "Moment Arm" in line and len(parts) == 4:
            current_section = "moment_arm"
            continue

        # Skip headers
        if parts[0] in ["x", "y", "z"]:
            continue

        # Process data rows
        if len(parts) == 4 and current_section:
            try:
                point_name = parts[0].strip()

                # Validate all coordinate values are non-empty and numeric
                if not parts[1].strip() or not parts[2].strip() or not parts[3].strip():
                    continue  # Skip rows with empty coordinates

                # Convert from metric (mm) to metric (meters)
                x_val = float(parts[1].strip()) * mm_to_m
                y_val = float(parts[2].strip()) * mm_to_m
                z_val = float(parts[3].strip()) * mm_to_m

                # Skip if point name is empty or just coordinate labels
                if not point_name or point_name.lower() in ["x", "y", "z"]:
                    continue

                if current_section == "inboard":
                    inboard_points[point_name] = {"x": x_val, "y": y_val, "z": z_val}
                elif current_section == "outboard":
                    outboard_points[point_name] = {"x": x_val, "y": y_val, "z": z_val}
                elif current_section == "tire_contact":
                    tire_contact = {"x": x_val, "y": y_val, "z": z_val}
                elif current_section == "moment_arm":
                    if "Moment Center" in point_name:
                        moment_center = {"x": x_val, "y": y_val, "z": z_val}

            except (ValueError, IndexError):
                # Skip malformed rows but continue processing
                print(
                    f"Warning: Skipping malformed line {line_num} in {suspension_type} CSV: {line}"
                )
                continue

    # Strict validation - all data must be present
    if not inboard_points:
        raise ValueError(f"No inboard points found in {suspension_type} data")
    if not outboard_points:
        raise ValueError(f"No outboard points found in {suspension_type} data")
    if tire_contact is None:
        raise ValueError(f"Tire contact point not found in {suspension_type} data")
    if moment_center is None:
        raise ValueError(f"Moment center not found in {suspension_type} data")

    # Validate required suspension points exist
    required_points = ["Up-Fore", "Low-Fore"]
    for point in required_points:
        if point not in outboard_points:
            available_outboard = list(outboard_points.keys())
            raise ValueError(
                f"Required {suspension_type} outboard point '{point}' not found. Available points: {available_outboard}"
            )
        if point not in inboard_points:
            available_inboard = list(inboard_points.keys())
            raise ValueError(
                f"Required {suspension_type} inboard point '{point}' not found. Available points: {available_inboard}"
            )

    print(f"Successfully loaded {suspension_type} suspension:")
    print(f"  Inboard points: {list(inboard_points.keys())}")
    print(f"  Outboard points: {list(outboard_points.keys())}")
    print(f"  Tire contact: {tire_contact}")
    print(f"  Moment center: {moment_center}")

    return {
        "inboard_points": inboard_points,
        "outboard_points": outboard_points,
        "tire_contact": tire_contact,
        "moment_center": moment_center,
    }


# T = r x F
# T = torque vector, r = moment arm vector from center to tire contact p, F = force vector at tire contact point
# Force magnitudes are dif cuz dif weight distribution between front and rear axle


def calculate_chassis_twist_moment(tire_forces, tire_contact, moment_center):

    # Moment arm vector from center to contact point
    moment_arm = np.array(
        [
            tire_contact["x"] - moment_center["x"],
            tire_contact["y"] - moment_center["y"],
            tire_contact["z"] - moment_center["z"],
        ]
    )

    # Cross product gives torque vector
    torque_vector = np.cross(moment_arm, tire_forces)

    # Magnitude is the twisting moment
    twist_moment = np.linalg.norm(torque_vector)

    return twist_moment, torque_vector, moment_arm


# Hooke's law for torsion: θ = M / k_torsional
# Assumes Chasis acts like a torsional spring - Tor Spring Theory


def calculate_chassis_twist_angle(twist_moment, torsional_stiffness):

    if torsional_stiffness <= 0:
        raise ValueError("Torsional stiffness must be positive")

    return twist_moment / torsional_stiffness


# track width = 2 * abs(tire_contact["y"]) - technically assumes symetric sus geomenty but like idk wha t to do bout this
# vertical_differential = track_width * twist_angle_rad
# arm_length = √[(y_out - y_in)² + (z_out - z_in)²]  || effective_radius = (upper_arm + lower_arm) / 2
# ^^^ fancy pythagorean theorem to calculate arm lengths
# camber_change = vertical_differential / effective_radius - assumes tanTheta = theta for small angles
# toe_change = chassis_twist × coupling_factor
# ^^^ I used two dif tou_coupling factors sourced from google lamo - 0.1 for rear, 0.12 for front


def calculate_suspension_geometry_effects(
    chassis_twist_deg, suspension_data, suspension_type
):

    inboard_points = suspension_data["inboard_points"]
    outboard_points = suspension_data["outboard_points"]
    tire_contact = suspension_data["tire_contact"]

    # Track width calculation (symmetric assumption)
    track_width = 2 * abs(tire_contact["y"])

    # Chassis twist causes differential vertical movement
    # Equation: vertical_diff = track_width * twist_angle_rad
    twist_angle_rad = np.radians(chassis_twist_deg)
    vertical_differential = track_width * twist_angle_rad

    # Calculate suspension arm lengths using Euclidean distance
    upper_arm_length = np.linalg.norm(
        [
            outboard_points["Up-Fore"]["y"] - inboard_points["Up-Fore"]["y"],
            outboard_points["Up-Fore"]["z"] - inboard_points["Up-Fore"]["z"],
        ]
    )

    lower_arm_length = np.linalg.norm(
        [
            outboard_points["Low-Fore"]["y"] - inboard_points["Low-Fore"]["y"],
            outboard_points["Low-Fore"]["z"] - inboard_points["Low-Fore"]["z"],
        ]
    )

    effective_radius = (upper_arm_length + lower_arm_length) / 2

    if effective_radius <= 0:
        raise ValueError(f"Invalid {suspension_type} suspension geometry")

    # Camber change from differential movement
    # Equation: camber_change = vertical_differential / effective_radius
    camber_change_rad = vertical_differential / effective_radius
    camber_change_deg = np.degrees(camber_change_rad)

    # Toe change from chassis twist (empirical coupling factors)
    toe_coupling_factor = (
        0.1 if suspension_type == "rear" else 0.12
    )  ###############################################################################
    toe_change_deg = chassis_twist_deg * toe_coupling_factor

    total_alignment_change = np.sqrt(camber_change_deg**2 + toe_change_deg**2)

    return {
        "camber_change": camber_change_deg,
        "toe_change": toe_change_deg,
        "total_change": total_alignment_change,
        "track_width": track_width,
        "vertical_differential": vertical_differential,
        "upper_arm_length": upper_arm_length,
        "lower_arm_length": lower_arm_length,
        "effective_radius": effective_radius,
        "suspension_type": suspension_type,
    }


# F_max = μ × N = μ × (W/2)
# F_lateral = |lateral_g| × (vehicle_mass/2)
# slip_error = camber_contribution + toe_contribution ||camber_contribution = |camber_change| × 0.8 || toe_contribution = |toe_change| × 1.2
# grip_loss_% = max_loss × (1 - exp(-sensitivity × slip_error))
# assumes exponential saturation tire model,
# more google vals: Front camber sensitivity = 1.1, toe sensitivity = 1.2 || Rear camber sensitivity = 1.0, toe sensitivity = 1.0


def calculate_tire_grip_loss(alignment_change, vehicle_mass_kg, lateral_g, tire_mu):
    """
    Calculate grip loss using exponential saturation tire model
    Equation: Loss = Max_Loss * (1 - exp(-sensitivity * error))
    """
    if vehicle_mass_kg <= 0 or tire_mu <= 0:
        raise ValueError("Vehicle mass and tire mu must be positive")

    # Maximum grip per axle (in Newtons)
    max_grip_force = tire_mu * (vehicle_mass_kg * g / 2)

    # Current lateral force demand per axle (in Newtons)
    lateral_force_demand = abs(lateral_g) * (vehicle_mass_kg * g / 2)

    # Convert alignment changes to effective slip angle error
    camber_contribution = (
        abs(alignment_change["camber_change"]) * 0.8
    )  ######################################
    toe_contribution = (
        abs(alignment_change["toe_change"]) * 1.2
    )  ##############################################
    # Adjust contributions based on suspension type

    # Front/rear sensitivity differences
    if alignment_change.get("suspension_type") == "front":
        camber_contribution *= 1.1  ###############################################
        toe_contribution *= 1.2  ###############################################

    effective_slip_angle_error = camber_contribution + toe_contribution

    # Exponential saturation tire model
    max_grip_loss_percent = 90.0  # Maximum grip loss percentage ##############################################################
    sensitivity = 0.05  # Sensitivity factor for slip angle error ###############################################################

    grip_loss_percentage = max_grip_loss_percent * (
        1.0 - np.exp(-sensitivity * effective_slip_angle_error)
    )

    # Ensure minimum loss for any misalignment
    if effective_slip_angle_error > 0.01:
        grip_loss_percentage = max(0.1, grip_loss_percentage)

    grip_loss_percentage = min(max_grip_loss_percent, grip_loss_percentage)

    grip_loss_force = max_grip_force * (grip_loss_percentage / 100.0)
    grip_utilization = (lateral_force_demand / max_grip_force) * 100
    available_grip_after_loss = max_grip_force - grip_loss_force

    safety_factor = (
        available_grip_after_loss / lateral_force_demand
        if lateral_force_demand > 0
        else float("inf")
    )

    return {
        "grip_loss_percentage": grip_loss_percentage,
        "grip_loss_force": grip_loss_force,
        "grip_utilization": grip_utilization,
        "max_grip_force": max_grip_force,
        "lateral_force_demand": lateral_force_demand,
        "available_grip_after_loss": available_grip_after_loss,
        "safety_factor": safety_factor,
        "effective_slip_angle_error": effective_slip_angle_error,
        "suspension_type": alignment_change.get("suspension_type", "unknown"),
    }


# Looks at weight distribution between front and rear axles
# Lateral forces - cornering force dist
# Longitudinal forces - braking/acceleration force dist
## Vertical forces - static weight dist
# assumes fixed weight distribution + linear weight transfer


def get_force_distribution_factors(suspension_type, longitudinal_g):

    if suspension_type == "front":
        lateral_factor = 0.45  # Front handles 60% of lateral force ###################################################### ANDREW
        longitudinal_factor = (
            0.55 if longitudinal_g < 0 else 0.4
        )  # More braking, less acceleration ################################ ANDREW
        vertical_factor = 0.45  # Less static weight ##########################################################################
    elif suspension_type == "rear":
        lateral_factor = 0.55  # Rear handles 40% of lateral force ############################################################
        longitudinal_factor = (
            0.3 if longitudinal_g < 0 else 0.6
        )  # Less braking, more acceleration ################################
        vertical_factor = 0.55  # More static weight #########################################################################
    else:  # combined
        lateral_factor = 1.0
        longitudinal_factor = 1.0
        vertical_factor = 1.0

    return lateral_factor, longitudinal_factor, vertical_factor


# Summary^^^^^^^
# Lateral || FRONT: 40%, REAR: 46%
# Longitudinal (breaking) || FRONT: 70%, REAR 30% braking,
# Longituduinal (accel) 40% , REAR: 60%
# Vertical (static) || FRONT: 45%, REAR: 55%


# SCRIPT WOW YOU MADE IT - now get graphs

# Walkthrough or summary V2
# Force dist -> determine tire forces
# chassis twist moment -> calculate chassis twist angle / tors loading
# chassis twist angle -> calculate suspension geometry effects
# suspension geometry effects -> calculate alignment changes
# alignement changes -> calculate tire grip loss


def analyze_suspension_system(
    vehicle_mass_kg,
    load_case,
    torsional_stiffness_range,
    suspension_type,
    suspension_data,
):
    """
    Main analysis function
    """
    if vehicle_mass_kg <= 0:
        raise ValueError("Vehicle mass must be positive")

    # Get force distribution factors
    lat_factor, long_factor, vert_factor = get_force_distribution_factors(
        suspension_type, load_case["Long G"]
    )

    # Calculate tire forces for this axle (in Newtons)
    tire_forces = np.array(
        [
            load_case["Lat G"] * vehicle_mass_kg * g * lat_factor,
            load_case["Long G"] * vehicle_mass_kg * g * long_factor,
            -vehicle_mass_kg * g * vert_factor,
        ]
    )

    results = {
        "grip_loss_data": [],
        "twist_angles": [],
        "twist_moments": [],
        "alignment_changes": [],
    }

    for k_torsional in torsional_stiffness_range:
        if k_torsional <= 0:
            raise ValueError("Torsional stiffness must be positive")

        # Step 1: Calculate chassis twisting moment
        twist_moment, torque_vector, moment_arm = calculate_chassis_twist_moment(
            tire_forces,
            suspension_data["tire_contact"],
            suspension_data["moment_center"],
        )
        results["twist_moments"].append(twist_moment)

        # Step 2: Calculate chassis twist angle
        chassis_twist_deg = calculate_chassis_twist_angle(twist_moment, k_torsional)
        results["twist_angles"].append(chassis_twist_deg)

        # Step 3: Calculate suspension geometry effects
        alignment_change = calculate_suspension_geometry_effects(
            chassis_twist_deg, suspension_data, suspension_type
        )
        results["alignment_changes"].append(alignment_change)

        # Step 4: Calculate tire grip loss
        grip_data = calculate_tire_grip_loss(
            alignment_change, vehicle_mass_kg, load_case["Lat G"], tire_mu
        )
        results["grip_loss_data"].append(grip_data)

    return results


# Second set of graphs - works identically as in V9


def plot_mass_line_differences(
    suspension_type,
    suspension_data,
    max_turn_case,
    torsional_stiffness_range,
    vehicle_masses,
    output_dir,
):
    """
    Generate a graph showing percentage differences between mass lines
    across the full torsional stiffness range
    """
    # Calculate differences for all stiffness values
    stiffness_values = []
    mass_pair_differences = {
        f"{vehicle_masses[i]} to {vehicle_masses[i+1]} kg": []
        for i in range(len(vehicle_masses) - 1)
    }
    overall_spreads = []

    # Calculate grip loss data for all masses across stiffness range
    all_grip_data = {}
    for mass in vehicle_masses:
        results = analyze_suspension_system(
            mass,
            max_turn_case,
            torsional_stiffness_range,
            suspension_type,
            suspension_data,
        )
        all_grip_data[mass] = [
            data["grip_loss_percentage"] for data in results["grip_loss_data"]
        ]

    # Calculate differences at each stiffness point
    for i, stiffness in enumerate(torsional_stiffness_range):
        stiffness_values.append(stiffness)

        # Calculate pairwise differences
        for j in range(len(vehicle_masses) - 1):
            mass1, mass2 = vehicle_masses[j], vehicle_masses[j + 1]
            diff = abs(all_grip_data[mass2][i] - all_grip_data[mass1][i])
            mass_pair_differences[f"{mass1} to {mass2} kg"].append(diff)

        # Calculate overall spread (max - min)
        grip_values = [all_grip_data[mass][i] for mass in vehicle_masses]
        overall_spread = max(grip_values) - min(grip_values)
        overall_spreads.append(overall_spread)

    # Create the plot
    plt.figure(figsize=(12, 8))

    # Plot pairwise differences
    colors = ["red", "blue", "green", "orange", "purple"]
    for i, (pair_name, differences) in enumerate(mass_pair_differences.items()):
        plt.semilogx(
            stiffness_values,
            differences,
            label=f"{pair_name} difference",
            linewidth=2,
            color=colors[i % len(colors)],
            linestyle="-",
        )

    # Plot overall spread
    plt.semilogx(
        stiffness_values,
        overall_spreads,
        label="Overall spread (max-min)",
        linewidth=3,
        color="black",
        linestyle="--",
    )

    # Highlight the torsion val point
    target_stiffness = 1e3  ############################################################################################################
    closest_idx = np.argmin(np.abs(np.array(stiffness_values) - target_stiffness))
    plt.axvline(
        x=stiffness_values[closest_idx],
        color="gray",
        linestyle=":",
        alpha=0.7,
        linewidth=2,
    )
    plt.text(
        stiffness_values[closest_idx],
        plt.ylim()[1] * 0.8,
        f"10^3 N·m/deg",  ##############################################
        rotation=90,
        ha="right",
        va="top",
        fontsize=10,
        alpha=0.7,
    )

    plt.title(
        f"Mass Line Differences - {suspension_type.title()} Suspension\nvs Chassis Torsional Stiffness",
        fontsize=14,
    )
    plt.xlabel("Chassis Torsional Stiffness (N·m/deg)", fontsize=12)
    plt.ylabel("Grip Loss Difference (%)", fontsize=12)
    plt.legend(loc="upper right", fontsize=10)
    plt.grid(True, alpha=0.3)

    # Add annotations
    plt.text(
        0.02,
        0.98,
        f'Load Case: Lat G = {max_turn_case["Lat G"]:.2f}',
        transform=plt.gca().transAxes,
        fontsize=10,
        verticalalignment="top",
        bbox=dict(boxstyle="round", facecolor="wheat", alpha=0.5),
    )

    plt.tight_layout()
    plt.savefig(f"{output_dir}\\mass_differences_{suspension_type}.png", dpi=300)
    plt.show()

    # Print summary statistics
    print(f"\n=== {suspension_type.upper()} MASS LINE DIFFERENCE ANALYSIS ===")
    print(f"At 10^4 N·m/deg stiffness:")
    for pair_name, differences in mass_pair_differences.items():
        print(f"  {pair_name}: {differences[closest_idx]:.3f}% difference")
    print(f"  Overall spread: {overall_spreads[closest_idx]:.3f}%")

    # Find where differences are largest and smallest
    max_spread_idx = np.argmax(overall_spreads)
    min_spread_idx = np.argmin(overall_spreads)

    print(
        f"Maximum spread: {overall_spreads[max_spread_idx]:.3f}% at {stiffness_values[max_spread_idx]:.0e} N·m/deg"
    )
    print(
        f"Minimum spread: {overall_spreads[min_spread_idx]:.3f}% at {stiffness_values[min_spread_idx]:.0e} N·m/deg"
    )

    return mass_pair_differences, overall_spreads, stiffness_values


##Lap sim I think


# F_centripetal = mv²/r = available_grip_force


def calculate_corner_exit_speed(
    entry_speed, corner_radius, available_grip_force, vehicle_mass
):

    # Maximum cornering speed limited by available grip
    max_corner_speed = np.sqrt(available_grip_force * corner_radius / vehicle_mass)

    # Corner speed is limited by entry speed and grip limit
    corner_speed = min(entry_speed, max_corner_speed)

    return corner_speed


# F=ma except F is always grip


def calculate_straight_acceleration(
    current_speed,
    available_grip_force,
    vehicle_mass,
    straight_length,
    max_speed=60,  # ####################################### Use these forthe non static accel
    motor_power_kw=80,  # Assumed motor power (kW) #######################################
    motor_torque_nm=250,  # Assumed max torque (Nm) #######################################
):
    """
    Simulate acceleration over a straight, considering both grip and motor limits.
    """
    # Maximum acceleration limited by available grip
    max_acceleration_grip = (
        available_grip_force / vehicle_mass
    )  # #######################################

    # Convert power to watts
    motor_power_w = motor_power_kw * 1000  # #######################################

    dt = 0.1  # time step (seconds) #######################################
    distance_covered = 0
    speed = current_speed
    time_elapsed = 0

    while distance_covered < straight_length and speed < max_speed:
        # Power-limited acceleration: P = F*v => F = P/v, a = F/m
        if speed > 0.1:
            max_accel_power = min(
                motor_power_w / (speed * vehicle_mass), 99
            )  # Avoid div by zero, cap accel #######################################
        else:
            max_accel_power = motor_torque_nm / (
                0.3 * vehicle_mass
            )  # Assume 0.3m wheel radius #######################################

        # Torque-limited acceleration at low speed
        max_accel_torque = motor_torque_nm / (
            0.3 * vehicle_mass
        )  # 0.3m wheel radius #######################################

        # Net acceleration is limited by grip, power, and torque
        net_acceleration = min(
            max_acceleration_grip, max_accel_power, max_accel_torque
        )  # #######################################

        # Update speed and position
        speed += net_acceleration * dt
        distance_covered += speed * dt
        time_elapsed += dt

        # Safety check
        if (
            time_elapsed > 30
        ):  # 30 second limit for straight   #######################################
            break

    return min(speed, max_speed), time_elapsed


def simulate_lap_time(
    track_config,
    vehicle_mass,
    torsional_stiffness,
    suspension_configs,
    max_turn_case,
    base_corner_radius=30,
    max_speed=60,
):  ###########################################################################

    total_time = 0
    current_speed = 0  # Starting speed (m/s) ####################################################################################################3

    # Pre-calculate grip loss for both suspensions at this stiffness
    front_results = analyze_suspension_system(
        vehicle_mass,
        max_turn_case,
        np.array([torsional_stiffness]),
        "front",
        suspension_configs["front"],
    )
    rear_results = analyze_suspension_system(
        vehicle_mass,
        max_turn_case,
        np.array([torsional_stiffness]),
        "rear",
        suspension_configs["rear"],
    )

    # Use worst-case grip loss (limiting factor)
    front_available_grip = front_results["grip_loss_data"][0][
        "available_grip_after_loss"
    ]
    rear_available_grip = rear_results["grip_loss_data"][0]["available_grip_after_loss"]
    limiting_grip = min(front_available_grip, rear_available_grip)

    # Simulate track sections
    section_times = []
    section_speeds = []

    for i, (section_type, section_data) in enumerate(track_config):
        if section_type == "straight":
            straight_length = section_data
            exit_speed, section_time = calculate_straight_acceleration(
                current_speed, limiting_grip, vehicle_mass, straight_length, max_speed
            )
            section_times.append(section_time)
            section_speeds.append(exit_speed)
            current_speed = exit_speed

        elif section_type == "corner":
            # For corners, section_data could be radius or use base_corner_radius
            corner_radius = (
                section_data
                if isinstance(section_data, (int, float))
                else base_corner_radius
            )

            # Calculate time to traverse corner
            corner_speed = calculate_corner_exit_speed(
                current_speed, corner_radius, limiting_grip, vehicle_mass
            )

            # Corner traverse time (simplified: circumference/4 at corner speed)
            corner_arc_length = 2 * np.pi * corner_radius / 4  # 90-degree turn
            corner_time = corner_arc_length / max(
                corner_speed, 1
            )  # Avoid division by zero

            section_times.append(corner_time)
            section_speeds.append(corner_speed)
            current_speed = corner_speed

    total_time = sum(section_times)

    return {
        "total_time": total_time,
        "section_times": section_times,
        "section_speeds": section_speeds,
        "limiting_grip": limiting_grip,
    }


def create_track_configurations():

    track = [  ###################################################################################################################
        ("straight", 100),  # 100m straight
        ("corner", 40),  # 40m radius corner
        ("straight", 80),
        ("corner", 35),
        ("straight", 120),
        ("corner", 45),
        ("straight", 90),
        ("corner", 30),
        ("straight", 70),
        ("corner", 40),
    ]

    return track


def plot_lap_time_analysis(
    vehicle_masses,
    torsional_stiffness_range,
    suspension_configs,
    max_turn_case,
    output_dir,
):
    """
    Generate a graph showing lap time analysis
    """
    fig, axes = plt.subplots(1, 2, figsize=(15, 6))

    # Plot 1: Lap Time vs Chassis Torsional Stiffness (different masses)
    ax1 = axes[0]
    for mass in vehicle_masses:
        lap_times = []
        for stiffness in torsional_stiffness_range:
            # Call analyze_suspension_system for both front and rear, use limiting grip
            front_results = analyze_suspension_system(
                mass,
                max_turn_case,
                np.array([stiffness]),
                "front",
                suspension_configs["front"],
            )
            rear_results = analyze_suspension_system(
                mass,
                max_turn_case,
                np.array([stiffness]),
                "rear",
                suspension_configs["rear"],
            )
            front_grip = front_results["grip_loss_data"][0]["available_grip_after_loss"]
            rear_grip = rear_results["grip_loss_data"][0]["available_grip_after_loss"]
            limiting_grip = min(front_grip, rear_grip)
            # Simulate lap time with limiting grip
            result = simulate_lap_time(
                create_track_configurations(),
                mass,
                stiffness,
                suspension_configs,
                max_turn_case,
            )
            lap_times.append(result["total_time"])
        ax1.semilogx(
            torsional_stiffness_range, lap_times, linewidth=2, label=f"{mass} kg"
        )
    ax1.set_title("Lap Time vs Chassis Torsional Stiffness", fontsize=12)
    ax1.set_xlabel("Chassis Torsional Stiffness (N·m/deg)", fontsize=10)
    ax1.set_ylabel("Lap Time (seconds)", fontsize=10)
    ax1.legend(title="Vehicle Mass", loc="upper right", fontsize=8)
    ax1.grid(True, alpha=0.3)

    # Plot 2: Lap Time vs Vehicle Mass (different stiffnesses)
    ax2 = axes[1]
    stiffness_values = [1e2, 5e2, 1e3, 5e3, 1e4]
    for stiffness in stiffness_values:
        lap_times = []
        for mass in vehicle_masses:
            # Call analyze_suspension_system for both front and rear, use limiting grip
            front_results = analyze_suspension_system(
                mass,
                max_turn_case,
                np.array([stiffness]),
                "front",
                suspension_configs["front"],
            )
            rear_results = analyze_suspension_system(
                mass,
                max_turn_case,
                np.array([stiffness]),
                "rear",
                suspension_configs["rear"],
            )
            front_grip = front_results["grip_loss_data"][0]["available_grip_after_loss"]
            rear_grip = rear_results["grip_loss_data"][0]["available_grip_after_loss"]
            limiting_grip = min(front_grip, rear_grip)
            # Simulate lap time with limiting grip
            result = simulate_lap_time(
                create_track_configurations(),
                mass,
                stiffness,
                suspension_configs,
                max_turn_case,
            )
            lap_times.append(result["total_time"])
        ax2.plot(
            vehicle_masses,
            lap_times,
            linewidth=2,
            marker="o",
            label=f"{stiffness:.0e} N·m/deg",
        )
    ax2.set_title("Lap Time vs Vehicle Mass", fontsize=12)
    ax2.set_xlabel("Vehicle Mass (kg)", fontsize=10)
    ax2.set_ylabel("Lap Time (seconds)", fontsize=10)
    ax2.legend(title="Chassis Stiffness", loc="upper left", fontsize=8)
    ax2.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(
        f"{output_dir}\\lap_time_analysis_simplified.png", dpi=300, bbox_inches="tight"
    )
    plt.show()


def plot_lap_time_tradeoffs(
    vehicle_masses,
    torsional_stiffness_range,
    suspension_configs,
    max_turn_case,
    output_dir,
):
    """
    Generate lap time trade-off analysis similar to grip loss trade-offs
    """

    # Get track configuration
    track_config = create_track_configurations()

    # Set new mass and torsion for tradeoff plot
    avg_mass = (
        255 + 72.5748
    )  # Average mass for stiffness analysis ############################################
    target_stiffness = 3000  # Target stiffness for mass analysis ##########################################

    # Focused range for axes
    focused_stiffness_range = np.linspace(
        1000, 3000, 50
    )  #############################################  #############################################################################################################################################################
    masses = np.linspace(
        300, 700, 5
    )  #############################################################  #############################################################################################################################################################

    # === LAP TIME vs TORSIONAL STIFFNESS (at avg_mass) ===
    lap_times_vs_stiffness = []
    for stiffness in focused_stiffness_range:
        result = simulate_lap_time(
            track_config, avg_mass, stiffness, suspension_configs, max_turn_case
        )
        lap_times_vs_stiffness.append(result["total_time"])

    # === LAP TIME vs MASS (at target_stiffness) ===
    lap_times_vs_mass = []
    for mass in masses:
        result = simulate_lap_time(
            track_config, mass, target_stiffness, suspension_configs, max_turn_case
        )
        lap_times_vs_mass.append(result["total_time"])

    # === CALCULATE INTERSECTION POINT ===
    intersection_result = simulate_lap_time(
        track_config, avg_mass, target_stiffness, suspension_configs, max_turn_case
    )
    intersection_time = intersection_result["total_time"]

    # === CALCULATE GRADIENTS (fix for NameError) ===
    stiffness_gradient = np.gradient(lap_times_vs_stiffness, focused_stiffness_range)
    avg_stiffness_gradient = np.mean(np.abs(stiffness_gradient))
    mass_gradient = np.gradient(lap_times_vs_mass, masses)
    avg_mass_gradient = np.mean(np.abs(mass_gradient))

    # === CREATE DUAL-AXIS PLOT ===
    fig, ax1 = plt.subplots(figsize=(14, 8))

    # Primary axis: Lap Time vs Torsional Stiffness
    color1 = "tab:blue"
    ax1.set_xlabel(
        "Chassis Torsional Stiffness (N·m/deg)", fontsize=12, color=color1
    )  ###
    ax1.set_ylabel("Lap Time vs Stiffness (seconds)", fontsize=12, color=color1)  ###
    line1 = ax1.plot(
        focused_stiffness_range,
        lap_times_vs_stiffness,
        color=color1,
        linewidth=3,
        label=f"Lap Time vs Stiffness (Mass = {avg_mass:.1f} kg)",
    )
    ax1.set_xlim(
        1000, 3000
    )  #################################################################################################################################################################
    ax1.set_xticks(
        [1000, 1500, 2000, 2500, 3000]
    )  #############################################################################################################################################################
    ax1.tick_params(axis="y", labelcolor=color1)
    ax1.tick_params(axis="x", labelcolor=color1)
    ax1.grid(True, alpha=0.3)
    ax1.axvline(
        x=target_stiffness, color=color1, linestyle="--", alpha=0.7, linewidth=2
    )

    # Secondary axis: Lap Time vs Mass
    ax2 = ax1.twiny()
    color2 = "tab:red"
    ax2.set_xlabel("Vehicle Mass (kg)", fontsize=12, color=color2)
    line2 = ax2.plot(
        masses,
        lap_times_vs_mass,
        color=color2,
        linewidth=3,
        marker="o",
        label=f"Lap Time vs Mass (Stiffness = {target_stiffness:.0e} N·m/deg)",
    )
    ax2.tick_params(axis="x", labelcolor=color2)
    ax2.axvline(x=avg_mass, color=color2, linestyle="--", alpha=0.7, linewidth=2)

    # Center both axes on 1500 (torsion) and 500 (mass)
    ax1.set_xlim(target_stiffness - 500, target_stiffness + 500)
    ax1.set_xticks([target_stiffness - 500, target_stiffness, target_stiffness + 500])
    ax2.set_xlim(avg_mass - 200, avg_mass + 200)  ##################
    ax2.set_xticks([avg_mass - 200, avg_mass, avg_mass + 200])

    # Center y-axis on intersection point
    intersection_y = intersection_time
    y_margin = (
        (
            max(lap_times_vs_mass + lap_times_vs_stiffness)
            - min(lap_times_vs_mass + lap_times_vs_stiffness)
        )
        * 0.25
        if max(lap_times_vs_mass + lap_times_vs_stiffness)
        > min(lap_times_vs_mass + lap_times_vs_stiffness)
        else 1
    )
    ax1.set_ylim(intersection_y - y_margin, intersection_y + y_margin)

    plt.title(
        f"Lap Time Trade-off Analysis\n" f"d(Time)/d(Stiffness) vs d(Time)/d(Mass)",
        fontsize=14,
        pad=20,
    )  #############################################################################################################################################################

    textstr = f"Sensitivity Analysis:\n"
    textstr += (
        f"Avg |d(Time)/d(Stiffness)| = {avg_stiffness_gradient:.6f} s/(N·m/deg)\n"
    )
    textstr += f"Avg |d(Time)/d(Mass)| = {avg_mass_gradient:.4f} s/kg\n\n"
    textstr += f"Intersection Point:\n"
    textstr += f"At {target_stiffness:.0e} N·m/deg & {avg_mass:.1f} kg: {intersection_time:.2f} seconds\n\n"
    textstr += f'Load Case: Lat G = {max_turn_case["Lat G"]:.2f}'

    props = dict(boxstyle="round", facecolor="wheat", alpha=0.8)
    ax1.text(
        0.02,
        0.98,
        textstr,
        transform=ax1.transAxes,
        fontsize=10,
        verticalalignment="top",
        bbox=props,
    )

    # Combine legends
    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, labels1 + labels2, loc="upper right", fontsize=10)

    plt.tight_layout()
    plt.savefig(
        f"{output_dir}\\lap_time_tradeoff_analysis.png", dpi=300, bbox_inches="tight"
    )
    plt.show()

    # === DETAILED NUMERICAL ANALYSIS ===
    print(f"\n--- SENSITIVITY ANALYSIS RESULTS ---")
    print(f"Average |d(Time)/d(Stiffness)|: {avg_stiffness_gradient:.6f} s/(N·m/deg)")
    print(f"Average |d(Time)/d(Mass)|: {avg_mass_gradient:.4f} s/kg")

    # Find regions of maximum sensitivity
    max_stiffness_sens_idx = np.argmax(np.abs(stiffness_gradient))
    max_mass_sens_idx = np.argmax(np.abs(mass_gradient))

    print(f"\nMaximum Stiffness Sensitivity:")
    print(f"  At {focused_stiffness_range[max_stiffness_sens_idx]:.0f} N·m/deg")
    print(f"  Gradient: {stiffness_gradient[max_stiffness_sens_idx]:.6f} s/(N·m/deg)")

    print(f"Maximum Mass Sensitivity:")
    print(f"  At {vehicle_masses[max_mass_sens_idx]:.1f} kg")
    print(f"  Gradient: {mass_gradient[max_mass_sens_idx]:.4f} s/kg")

    print(f"\n--- INTERSECTION POINT VERIFICATION ---")
    print(
        f"Intersection at Mass={avg_mass:.1f} kg, Stiffness={target_stiffness:.0e} N·m/deg:"
    )
    print(f"  Lap Time: {intersection_time:.2f} seconds")

    # Trade-off recommendations
    print(f"\n--- TRADE-OFF RECOMMENDATIONS ---")
    if avg_stiffness_gradient > avg_mass_gradient * 100:  # Adjust threshold as needed
        print("RECOMMENDATION: Focus on optimizing chassis torsional stiffness")
        print("Chassis stiffness has higher impact on lap time than mass")
    elif avg_mass_gradient * 100 > avg_stiffness_gradient:
        print("RECOMMENDATION: Focus on mass reduction")
        print("Vehicle mass has higher impact on lap time than chassis stiffness")
    else:
        print("RECOMMENDATION: Balanced approach")
        print("Both chassis stiffness and mass have significant impact")

    return {
        "avg_stiffness_gradient": avg_stiffness_gradient,
        "avg_mass_gradient": avg_mass_gradient,
        "lap_times_vs_stiffness": lap_times_vs_stiffness,
        "lap_times_vs_mass": lap_times_vs_mass,
        "intersection_point": intersection_time,
    }


def print_detailed_lap_analysis(
    vehicle_masses, torsional_stiffness_range, suspension_configs, max_turn_case
):
    """
    Print detailed numerical analysis of lap time performance
    """
    print(f"\n{'='*80}")
    print("DETAILED LAP TIME ANALYSIS")
    print(f"{'='*80}")

    # Get track configuration
    track_config = create_track_configurations()

    # Test conditions
    test_masses = [225, 250, 275]
    test_stiffnesses = [1e3, 2.5e3, 4e3]

    # Calculate track statistics
    total_straights = sum(
        data for section_type, data in track_config if section_type == "straight"
    )
    total_corners = sum(
        1 for section_type, data in track_config if section_type == "corner"
    )

    print(f"Track Layout: {total_straights}m straights, {total_corners} corners")

    # Performance matrix
    print(f"\nPerformance Matrix (Lap Time in seconds):")
    print(
        f"{'Mass (kg)':<10} {'100 N·m/deg':<12} {'1000 N·m/deg':<13} {'10000 N·m/deg':<14}"
    )
    print("-" * 50)

    for mass in test_masses:
        row_data = []
        for stiffness in test_stiffnesses:
            result = simulate_lap_time(
                track_config, mass, stiffness, suspension_configs, max_turn_case
            )
            row_data.append(f"{result['total_time']:.1f}")

        print(f"{mass:<10} {row_data[0]:<12} {row_data[1]:<13} {row_data[2]:<14}")

    # Find optimal configuration ##############################################################################333
    # Xiang rock climbing core - but should brute force every comb between mass and stiffness within range

    best_time = float("inf")
    best_config = None

    for mass in test_masses:
        for stiffness in test_stiffnesses:
            result = simulate_lap_time(
                track_config, mass, stiffness, suspension_configs, max_turn_case
            )
            if result["total_time"] < best_time:
                best_time = result["total_time"]
                best_config = (mass, stiffness, result)

    print(f"\nOptimal Configuration:")
    print(f"  Mass: {best_config[0]} kg")
    print(f"  Stiffness: {best_config[1]:.0e} N·m/deg")
    print(f"  Lap Time: {best_config[2]['total_time']:.2f} seconds")


# Modified main function to include simplified lap time simulation
def main_with_simplified_lap_sim():
    """
    Enhanced main function with simplified lap time simulation
    """
    # Load all data with strict validation (existing code)
    print("Loading and validating data...")
    load_cases = load_and_validate_data()
    rear_suspension = load_suspension_geometry(rear_points_file, "rear")
    front_suspension = load_suspension_geometry(front_points_file, "front")

    # Analysis parameters
    torsional_stiffness_range = np.logspace(1, 7, 50)
    vehicle_masses = [
        200,
        225,
        250,
        275,
    ]
    output_dir = r"C:\Users\mjn20\Documents\FSAE\Chasis Stiffness"

    # Find maximum lateral G case
    max_turn_case = load_cases.loc[load_cases["Lat G"].idxmax()]

    # Suspension configurations
    suspension_configs = {"front": front_suspension, "rear": rear_suspension}

    # NEW LAP TIME SIMULATION SECTION
    print(f"\n{'='*80}")
    print("RUNNING SIMPLIFIED LAP TIME SIMULATION")
    print(f"{'='*80}")

    # Generate lap time analysis plots (2 plots matching grip loss format)
    print("Generating lap time analysis plots...")
    plot_lap_time_analysis(
        vehicle_masses,
        torsional_stiffness_range,
        suspension_configs,
        max_turn_case,
        output_dir,
    )

    # Generate lap time trade-off analysis
    print("Generating lap time trade-off analysis...")
    plot_lap_time_tradeoffs(
        vehicle_masses,
        torsional_stiffness_range,
        suspension_configs,
        max_turn_case,
        output_dir,
    )

    # Print detailed numerical analysis
    print_detailed_lap_analysis(
        vehicle_masses, torsional_stiffness_range, suspension_configs, max_turn_case
    )

    # Final summary
    print(f"\n{'='*80}")
    print("LAP TIME ANALYSIS COMPLETE")
    print(f"{'='*80}")
    print(f"Lap time simulation completed")
    print(f"All plots saved to: {output_dir}")


# Run the simplified lap time function
if __name__ == "__main__":
    main_with_simplified_lap_sim()
