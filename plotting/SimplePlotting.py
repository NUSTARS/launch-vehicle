# quick plotting script
import pandas as pd
import matplotlib.pyplot as plt
import mplcursors
import numpy as np

def plot_altus(filename, title, metric=False):
    flight_data = pd.read_csv(filename)

    if not metric:
        flight_data['height'] = flight_data['height'] * 3.28084
        flight_data['speed'] = flight_data['speed'] * 3.28084
        flight_data['acceleration'] = flight_data['acceleration'] * 3.28084

    # Flight profile graph
    fig1, alt = plt.subplots()

    # Plot altitude and speed and acc with markers
    alt_line, = alt.plot(flight_data['time'], flight_data['height'], label='Altitude')
    alt.set_xlabel("Time [s]")
    alt.set_ylabel('Altitude [ft]' if not metric else 'Altitude [m]')
    alt.grid(True)

    speed = alt.twinx()
    spd_line, = speed.plot(flight_data['time'], flight_data['speed'], label='Velocity', color='tab:orange')
    speed.set_ylabel('Vertical Speed [ft/s]' if not metric else 'Velocity [m/s]')

    acc = alt.twinx()
    acc.spines["right"].set_position(("outward", 60))   # push spine out
    acc_line, = acc.plot(flight_data['time'], flight_data['acceleration'], label='Acceleration', color='tab:green')
    acc.set_ylabel('Vertical Acceleration [ft/s^2]' if not metric else 'Acceleration [m/s^2]')

    alt.legend(handles=[alt_line, spd_line, acc_line], loc='upper right')
    plt.title(f"Altus: {title}")

    # Enable hover on both data series
    cursor = mplcursors.cursor([alt_line, spd_line, acc_line], hover=True)
    cursor.connect("add", lambda sel: sel.annotation.set_text(
        f"t = {sel.target[0]:.2f}s\nval = {sel.target[1]:.2f}"))


    # Voltage graph
    fig2, alt = plt.subplots()
    alt_line, = alt.plot(flight_data['time'], flight_data['height'], label='Altitude')
    alt.set_xlabel("Time [s]")
    alt.set_ylabel('Altitude [ft]' if not metric else 'Altitude [m]')
    alt.grid(True)

    volt = alt.twinx()
    drogue, = volt.plot(flight_data['time'], flight_data['drogue_voltage'], label='Drogue Voltage', color='tab:orange')
    main, = volt.plot(flight_data['time'], flight_data['main_voltage'], label='Main Voltage', color='tab:green')
    volt.set_ylabel('Voltage')
    plt.title(f"Altus: {title}")
    volt.legend(handles=[alt_line, drogue, main], loc='upper right')




    #plt.show()

    return flight_data


############################################################################################################################################


def plot_blueraven(LR_filename, HR_filename, title):
    LR_data = pd.read_csv(LR_filename)
    HR_data = pd.read_csv(HR_filename)

    fig1, alt = plt.subplots()

    # Plot altitude and speed with markers
    blr_alt_line, = alt.plot(LR_data['Flight_Time_(s)'], LR_data['Baro_Altitude_AGL_(feet)'], label='Baro Altitude')
    alt.set_xlabel("Time (s)")
    alt.set_ylabel("Altitude (ft)")
    alt.grid(True)

    spd = alt.twinx()
    spd_line, = spd.plot(LR_data['Flight_Time_(s)'], LR_data['Velocity_Up'], label='Velocity', color='tab:orange')
    spd.set_ylabel('Vertical Speed (ft/s)')

    acc = alt.twinx()
    acc.spines["right"].set_position(("outward", 60))   # push spine out
    acc_line, = acc.plot(HR_data['Flight_Time_(s)'], np.sqrt(HR_data['Accel_X']**2 + HR_data['Accel_Y']**2 + HR_data["Accel_Z"]**2), color='tab:green', label='Acceleration (ft/s^2)')
    acc.set_ylabel("Acceleration (ft/s^2)")

    plt.title(f"Blue Raven: {title}")
    alt.legend(handles=[blr_alt_line, spd_line, acc_line])


    fig2, HR_graph = plt.subplots()
    x_accel, = HR_graph.plot(HR_data['Flight_Time_(s)'], HR_data['Accel_X'], label='X Acceleration')
    y_accel, = HR_graph.plot(HR_data['Flight_Time_(s)'], HR_data['Accel_Y'], label='Y Acceleration')
    z_accel, = HR_graph.plot(HR_data['Flight_Time_(s)'], HR_data['Accel_Z'], label='Z Acceleration')

    HR_graph.set_xlabel("Time [s]")
    HR_graph.set_ylabel("Acceleration [g's]")
    HR_graph.set_title("Blue Raven HR Accelerometer Flight Data")
    HR_graph.grid(True)
    HR_graph.legend()
    HR_graph.set_title(f'HR BlRv: {title}')


    fig3, voltage_graph = plt.subplots()
    apo_ch_line, = voltage_graph.plot(LR_data['Flight_Time_(s)'], LR_data['Apo_Volts'], label='Apo Volts')
    main_ch_line, = voltage_graph.plot(LR_data['Flight_Time_(s)'], LR_data['Main_Volts'], label='Main Volts')

    alt = voltage_graph.twinx()
    alt_line, = alt.plot(LR_data['Flight_Time_(s)'], LR_data['Baro_Altitude_AGL_(feet)'], color='tab:green', label='Altitude')
    alt.set_ylabel("Altitude [ft]")

    voltage_graph.set_xlabel("Flight Time")
    voltage_graph.set_ylabel("Volts")
    voltage_graph.set_title(f"Raven Voltage: {title}")
    voltage_graph.legend(handles=[apo_ch_line, main_ch_line, alt_line])
    voltage_graph.grid(True)


        # --- inertial flight path ---
    # Blue Raven logs inertial positions as 16-bit signed ints, which wrap at ±32768.
    # Unwrap them so the path is continuous.
    def _unwrap16(s):
        return np.unwrap(s.to_numpy(dtype=float), period=65536)

    dr = _unwrap16(LR_data['Inertial_DR_Position'])
    cr = _unwrap16(LR_data['Inertial_CR_position'])
    z  = _unwrap16(LR_data['Inertial_Altitude'])
    t  = LR_data['Flight_Time_(s)'].to_numpy()
    lat = np.sqrt(dr**2 + cr**2)

    # slice to only plot ascent
    i_apo = np.argmax(z)
    dr, cr, lat, z, t = dr[:i_apo+1], cr[:i_apo+1], lat[:i_apo+1], z[:i_apo+1], t[:i_apo+1]

        # --- 2D profile: altitude vs downrange ---
    fig5, profile = plt.subplots()
    sc2 = profile.scatter(lat, z, c=t, s=2)
    profile.plot(lat, z, color='gray', linewidth=0.5, alpha=0.5)

    profile.scatter(lat[0], z[0], color='tab:green', s=40, zorder=3, label='Start')
    profile.scatter(lat[i_apo], z[i_apo], color='tab:red', s=40, zorder=3,
                    label=f'Apogee ({z[i_apo]:.0f} ft)')

    profile.set_xlabel('Downrange (ft)')
    profile.set_ylabel('Altitude (ft)')
    profile.set_title(f'Altitude vs Downrange: {title}')
    profile.set_ylim(0, 9300)
    profile.set_aspect('equal', adjustable='datalim')  # true-scale trajectory shape
    profile.grid(True)
    fig5.colorbar(sc2, ax=profile, label='Flight Time (s)')
    profile.legend()


    # Enable hover on both data series
    cursor = mplcursors.cursor([blr_alt_line,
                                spd_line,
                                acc_line,  
                                apo_ch_line, 
                                main_ch_line, 
                                x_accel, 
                                y_accel, 
                                z_accel,
                                alt_line], 
                                hover=True)
    cursor.connect("add", lambda sel: sel.annotation.set_text(
        f"t = {sel.target[0]:.2f}s\nval = {sel.target[1]:.2f}"))




    
    return LR_data, HR_data


if __name__ == "__main__":
    # plot_altus('plotting\data-2026\FT3\Rocket_TeleMega.csv', 'FT3 Rocket')
    plot_blueraven('plotting\data-2026\FT3\Rocket_BlRv_LR.csv', 'plotting\data-2026\FT3\Rocket_BlRv_HR.csv', "FT3 Rocket") 

    # plot_altus('plotting\data-2026\FT3\Payload_TeleMega.csv', 'FT3 Payload')
    # plot_blueraven('plotting\data-2026\FT3\Payload_BlRv_LR.csv', 'plotting\data-2026\FT3\Payload_BlRv_HR.csv', "FT3 Payload")

    # plot_altus('plotting\data-2026\Midland\Rocket_TeleMega.csv', 'Midland Rocket')
    plot_blueraven('plotting\data-2026\Midland\Rocket_BlRv_LR.csv', 'plotting\data-2026\Midland\Rocket_BlRv_HR.csv', "Midland Rocket") 
    
    # plot_altus('plotting\data-2026\Midland\Payload_TeleMega.csv', 'Midland Payload')

    plt.tight_layout()
    plt.show()



