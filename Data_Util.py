from Setup import *

from skspatial.objects import Plane, Point, Vector
from skspatial.plotting import plot_3d
plt.rcParams.update({
    'font.size': 14,  # Increase the base font size
    'axes.titlesize': 16,  # Title font size
    'axes.labelsize': 12,  # Axis label font size
    'xtick.labelsize': 12,  # X-tick label font size
    'ytick.labelsize': 12,  # Y-tick label font size
    'legend.fontsize': 12,  # Legend font size
    'figure.titlesize': 18  # Figure title font size
})

def get_data():
    data = h5py.File(data_path, 'r')
    return data

def normalize(points, one_d=False):
    
    if one_d:
        return (points - np.mean(points)) / np.std(points)
    
    mean_point = np.mean(points, axis=0)
    translated_points = points - mean_point

    max_distance = np.max(np.linalg.norm(translated_points, axis=1))
    normalized_points = translated_points / max_distance * 0.5
    
    return normalized_points 

def project_to_plane(pos, los):
    plane = Plane(point=[0, 0, 0], normal=los)
    projected_points = []
    for point in pos: 
        point_projected = plane.project_point(point)
        projected_points.append(point_projected)
    
    # return pos - np.dot(pos, los[:, np.newaxis]) * los

    return np.array(projected_points)



def convert_to_2d_coordinate(pos, los):
    arbitrary_vector = np.array([1, 0, 0]) if los[0] == 0 else np.array([0, 1, 0])
    basis_vector1 = np.cross(los, arbitrary_vector)
    basis_vector1 = basis_vector1 / np.linalg.norm(basis_vector1)
    basis_vector2 = np.cross(los, basis_vector1)

    # Transform the projected points into 2D coordinates on the plane
    plane_coordinates = np.dot(pos, np.array([basis_vector1, basis_vector2]).T)

    # Extract x and y coordinates from the 2D plane coordinates
    x_2d = plane_coordinates[:, 0]
    y_2d = plane_coordinates[:, 1]
    
    return np.array([x_2d, y_2d]).T


def getSubHalo_property(data, index, name, norm = False, isPos = False):
    Start = data['Indexes/Start'][index]
    End = data['Indexes/End'][index]
    property = data['Subhalo/' + name ][Start:End]
    
    if isPos:
        property = correct_boundary(property, data['Halos/Pos'][index])
        
    if norm:
        property = normalize(property)
        
    
    return property

# Correct boundary for subhalo position
def correct_boundary(SubhaloPos, HaloPos):
    # extend Halo pos to the same shape as SubhaloPos
    HaloPos = np.tile(HaloPos, (len(SubhaloPos), 1))
    
    relative_distance = SubhaloPos - HaloPos
    relative_distance[relative_distance > BoxSize/2] = relative_distance[relative_distance > BoxSize/2] - BoxSize
    relative_distance[relative_distance < -BoxSize/2] = relative_distance[relative_distance < -BoxSize/2] + BoxSize
    
    SubhaloPos = HaloPos + relative_distance
    return SubhaloPos
    

def plot_3d(points, los = None, view_angle = None):
    fig = plt.figure()
    ax = fig.add_subplot(111, projection='3d')

    # Plot data
    x = points[:,0]
    y = points[:,1]
    z = points[:,2]
    ax.scatter(x, y, z, c='#b9375e', marker='o', s=0.1)
    plt.xlabel('X')
    plt.ylabel('Y')
    ax.set_zlabel('Z')
    
    
    
    if los is not None:
        point_on_plane = np.array([0, 0, 0])

        # Calculate d in the plane equation ax + by + cz = d
        d = np.dot(los, point_on_plane)

        # Create a grid of points
        grid_range = np.linspace(-0.5, 0.5, 10)
        xx, yy = np.meshgrid(grid_range, grid_range)

        # Calculate corresponding z values
        if los[2] != 0:
            # The plane equation: n1*x + n2*y + n3*z = 0, solving for Z
            zz = (-los[0] * xx - los[1] * yy) / los[2]
            ax.plot_surface(xx, yy, zz, alpha=0.5, rstride=100, cstride=100)
        else:
            # When los[2] is zero, the plane is vertical
            if los[1] != 0:
                zz, xx = np.meshgrid(grid_range, grid_range)
                yy = (-los[0] * xx - los[2] * zz) / los[1]
                ax.plot_surface(xx, yy, zz, alpha=0.5, rstride=100, cstride=100)
            else:
                yy, zz = np.meshgrid(grid_range, grid_range)
                xx = (-los[1] * yy - los[2] * zz) / los[0]
                ax.plot_surface(xx, yy, zz, alpha=0.5, rstride=100, cstride=100)
        
        # plot line of sight as an arrow
        ax.quiver(0, 0, 0, -los[0], -los[1], -los[2], length=0.5, normalize=True, pivot='tip')
        plt.gca().set_aspect('equal')

        if view_angle is not None:
            ax.view_init(azim=view_angle[0], elev=view_angle[1])
    
    
    plt.savefig('3d_plot.pdf', bbox_inches='tight')

    
def get_los():
    return uniform_direction.rvs(3)

def estimate_ellipse(pos):
    ell = EllipseModel()
    try:
        estimation_success =  ell.estimate(pos)
    except:
        raise ValueError(f'Failed to estimate the ellipse! Number of points: {len(pos)}')
    
    if estimation_success:
        xc, yc, a, b, theta = ell.params
    else:
        raise ValueError(f'Failed to estimate the ellipse! Number of points: {len(pos)}')
    return xc, yc, a, b, theta

def get_major_axis(theta):
    major_axis = np.array([np.cos(theta), np.sin(theta)])
    
    # normalize the major axis vector
    major_axis = major_axis / np.linalg.norm(major_axis)
    return major_axis

def is_point_inside_ellipse(x, y, h, k, a, b):
    return ((x - h)**2 / a**2) + ((y - k)**2 / b**2) <= 1

def angles_between_vectors_2d(vectors, vector):
    # Normalize the vectors
    vectors_u = vectors / np.linalg.norm(vectors, axis=1)[:, np.newaxis]
    vector_u = vector / np.linalg.norm(vector)
    
    # Calculate the dot products and cross products
    dot_products = np.dot(vectors_u, vector_u)
    cross_products = np.cross(vectors_u, vector_u)
    
    # Calculate the angles using arctan2
    angles = np.arctan2(cross_products, dot_products)
    
    # Convert angles to range 0 to 2pi
    angles = np.mod(angles, 2 * np.pi)
    
    return angles

def plot_ellipse(h, k, a, b, phi=0, pos=None):
    # Generate points on the ellipse
    theta = np.linspace(0, 2 * np.pi, 100)
    cos_t = np.cos(theta)
    sin_t = np.sin(theta)
    
    # Parametric equations of the ellipse
    x = a * cos_t
    y = b * sin_t
    
    # Rotation matrix
    R = np.array([[np.cos(phi), -np.sin(phi)],
                  [np.sin(phi), np.cos(phi)]])
    
    # Rotate the ellipse
    ellipse = np.dot(R, np.array([x, y]))
    
    # Translate the ellipse
    ellipse[0, :] += h
    ellipse[1, :] += k
    
    major_axis_x = np.array([-a, a])
    major_axis_y = np.array([0, 0])
    major_axis = np.dot(R, np.array([major_axis_x, major_axis_y]))
    major_axis[0, :] += h
    major_axis[1, :] += k
    plt.plot(major_axis[0, :], major_axis[1, :], '#99cf57', label='Major Axis')
    
    # Plot the ellipse
    plt.plot(ellipse[0, :], ellipse[1, :], c="#BE9A60", label='Fitted Ellipse')
    plt.scatter(h, k, color='red')  # Mark the center
    plt.xlabel('X')
    plt.ylabel('Y')
    plt.axis('equal')
    plt.legend()
    # plt.title('Ellipse')
    plt.grid(True)
    
    if pos is not None:
        plt.scatter(pos[:, 0], pos[:, 1], s=0.1, c = "#b9375e")
    
    plt.savefig('ellipse_plot.pdf', bbox_inches='tight')


def get_subhalo_features(data, start, end, los, haloPos, isUchuu = False):
    
    if isUchuu:
        idx_stellar_mass_filter = np.where(data['Subhalo/SubhaloSM'][start:end] > 0)[0]
    else:
        idx_stellar_mass_filter = np.where(data['Subhalo/SubhaloMassType'][start:end,4] > 0)[0]
    
    subhalo_positions = data['Subhalo/SubhaloPos'][start:end][idx_stellar_mass_filter]
    subhalo_velocities = data['Subhalo/SubhaloVel'][start:end][idx_stellar_mass_filter]
    
    subhalo_positions = correct_boundary(subhalo_positions, haloPos)
    
    subhalo_positions = normalize(subhalo_positions)
    
    v_los = np.sum(subhalo_velocities*los, axis=1)
    
    mean_v_los = np.mean(v_los)
    
    # Subtract the mean velocity since it is not physical
    v_los = v_los - mean_v_los
    
    dispersion_v_los = np.std(v_los)
    
    # Get the position vectors
    projected_pos = project_to_plane(subhalo_positions, los)
    plane_pos = convert_to_2d_coordinate(projected_pos, los)
    
    radial_distance = np.linalg.norm(plane_pos, axis=1)
    
    # estimate the ellipse
    xc, yc, a, b, theta = estimate_ellipse(plane_pos)
    major_axis = get_major_axis(theta)
    
    # Calculate the angle between the position vector and the major axis
    angles = angles_between_vectors_2d(plane_pos, major_axis)
    
    # ellipticity
    try:
        ellipticity = 1 - b / a
    except ZeroDivisionError:
        ellipticity = 0
    
    # Number of points inside and outside of ellipse
    num_inside = np.sum(is_point_inside_ellipse(plane_pos[:, 0], plane_pos[:, 1], xc, yc, a, b))
    fraction_inside = num_inside / len(plane_pos)
    
    return v_los, radial_distance, angles, dispersion_v_los, ellipticity, fraction_inside
