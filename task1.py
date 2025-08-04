import cv2
import numpy as np
import random
from sklearn.cluster import DBSCAN

def sobel_edge_detection(image_path):
    img = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)

    sobel_x = np.array([[-1, 0, 1],
                         [-2, 0, 2],
                         [-1, 0, 1]])
    
    sobel_y = np.array([[-1, -2, -1],
                         [0,  0,  0],
                         [1,  2,  1]])
    
    height, width = img.shape
    
    gradient_magnitude = np.zeros((height, width))
    
    for i in range(1, height - 1):
        for j in range(1, width - 1):
            gx = np.sum(sobel_x * img[i-1:i+2, j-1:j+2])
            gy = np.sum(sobel_y * img[i-1:i+2, j-1:j+2])
            gradient_magnitude[i, j] = np.sqrt(gx**2 + gy**2)
    
    gradient_magnitude = (gradient_magnitude / gradient_magnitude.max()) * 255
    gradient_magnitude = gradient_magnitude.astype(np.uint8)
    
    return gradient_magnitude

def scharr_edge_detection(image_path):
    img = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
    
    scharr_x = np.array([[-3, 0, 3],
                          [-10, 0, 10],
                          [-3, 0, 3]])
    
    scharr_y = np.array([[-3, -10, -3],
                          [0,   0,  0],
                          [3,  10,  3]])
    
    gx = cv2.filter2D(img, cv2.CV_64F, scharr_x, borderType=cv2.BORDER_DEFAULT)
    gy = cv2.filter2D(img, cv2.CV_64F, scharr_y, borderType=cv2.BORDER_DEFAULT)
    
    gradient_magnitude = np.sqrt(gx**2 + gy**2)
    
    gradient_magnitude = (gradient_magnitude / gradient_magnitude.max()) * 255
    gradient_magnitude = gradient_magnitude.astype(np.uint8)
    
    return gradient_magnitude

def dbscan(X, eps, minPts):
    n = len(X)
    labels = [-1] * n 
    cluster_id = 0

    def euclidean_distance(p1, p2):
        return np.sqrt(np.sum((p1 - p2) ** 2))

    def region_query(point_idx):
        """Find neighbors within eps distance"""
        return [i for i in range(n) if euclidean_distance(X[point_idx], X[i]) <= eps]

    def expand_cluster(point_idx, neighbors):
        """Expands the cluster without adding new neighbors during iteration"""
        labels[point_idx] = cluster_id
        i = 0
        while i < len(neighbors):
            neighbor_idx = neighbors[i]
            if labels[neighbor_idx] == -1:
                labels[neighbor_idx] = cluster_id

            if labels[neighbor_idx] == -1: 
                labels[neighbor_idx] = cluster_id
                new_neighbors = region_query(neighbor_idx)
                if len(new_neighbors) >= minPts:
                    neighbors.extend([n for n in new_neighbors if n not in neighbors])  
            i += 1

    for i in range(n):
        if labels[i] != -1: 
            continue

        neighbors = region_query(i)

        if len(neighbors) < minPts:
            labels[i] = -1 
        else:
            expand_cluster(i, neighbors)
            cluster_id += 1

    return labels

def detect_balls(image_path):
    image = cv2.imread(image_path)
    # edges = sobel_edge_detection(image_path)
    # edges = scharr_edge_detection(image_path)
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    edges = cv2.Canny(blurred, 30, 80)
    #cv2.imshow("edges", edges)

    edge_coords = np.column_stack(np.where(edges > 0))
    edge_coords = edge_coords[:, [1,0]]
    clustering = DBSCAN(eps=2, min_samples=1).fit(edge_coords)
    
    labels = clustering.labels_
    unique_labels = np.unique(clustering.labels_[clustering.labels_ >= 0])

    # labels = np.array(dbscan(edge_coords, eps=50, minPts=50))
    # unique_labels = np.unique(labels[labels >= 0])

    balls = []
    
    for label in unique_labels:
        cluster_points = edge_coords[np.array(labels) == label]
        center = np.mean(cluster_points, axis=0)

        radius = np.max(np.linalg.norm(cluster_points - center, axis=1))
        
        balls.append({'center': center, 'radius': radius})
        
        cv2.circle(image, (int(center[0]), int(center[1])), 1, (0, 255, 0), 2)
        cv2.circle(image, (int(center[0]), int(center[1])), int(radius), (0, 0, 255), 2)

    cv2.imshow("Detected Balls", image)

    return balls

def calculate_trajectory_euler(start_pos,v0, k_m, g, frames, dt = 0.2):
    pos = np.array([start_pos[0],start_pos[1]], dtype=np.float32)
    v = np.array([v0[0],v0[1]], dtype=np.float32)
    positions = [np.array(start_pos)]
    for _ in range(int(frames/dt)):
        a = np.array([-k_m * v[0] * np.linalg.norm(v), -g - k_m * v[1] * np.linalg.norm(v)])
        v += a*dt
        pos += v*dt
        positions.append(pos.copy())
    return positions

def calculate_trajectory_rk4(start_pos, v0, k_m, g, frames, dt = 0.2):
    pos = np.array([start_pos[0],start_pos[1]], dtype=np.float32)
    v = np.array([v0[0],v0[1]], dtype=np.float32)
    positions = [np.array(start_pos)]
    
    def acceleration(v):
        speed = np.linalg.norm(v)
        return np.array([-k_m * v[0] * speed, -g - k_m * v[1] * speed])
    
    for _ in range(int(frames/dt)):
        k1_v = acceleration(v)
        k1_p = v
        
        k2_v = acceleration(v + 0.5 * k1_v)
        k2_p = v + 0.5 * k1_v
        
        k3_v = acceleration(v + 0.5 * k2_v)
        k3_p = v + 0.5 * k2_v
        
        k4_v = acceleration(v + k3_v)
        k4_p = v + k3_v
        
        v += (k1_v + 2 * k2_v + 2 * k3_v + k4_v)*dt / 6.0
        pos += (k1_p + 2 * k2_p + 2 * k3_p + k4_p)*dt/ 6.0
        
        positions.append(pos.copy())
    
    return positions


def shoot_for_correct_trajectory(start_pos, target_pos, k_m, g, tolerance, max_iters=100, frames=5):
    v = np.array([0.0, 0.0]) 
    delta = 1e-4 

    for _ in range(max_iters):
        positions = calculate_trajectory_rk4(start_pos, v, k_m, g, frames)
        error_vector = np.array(target_pos) - positions[-1]
        error = np.linalg.norm(error_vector)

        if error < tolerance:
            return positions

        J = np.zeros((2, 2))
        for i in range(2):
            v_perturbed = v.copy()
            v_perturbed[i] += delta
            perturbed_positions = calculate_trajectory_rk4(start_pos, v_perturbed,k_m, g, frames)
            perturbed_error_vector = np.array(target_pos) - perturbed_positions[-1]

            J[:, i] = (perturbed_error_vector - error_vector) / delta 
        try:
            delta_v = np.linalg.solve(J, error_vector)
        except np.linalg.LinAlgError:
            delta_v = np.zeros(2)

        v += -delta_v

    print("Warning: Newton's method did not converge.")
    return positions


def animate(image_path,k_m, g):
    balls = detect_balls(image_path)

    image = cv2.imread(image_path)
    width,height, _ = image.shape
    start_pos = (random.randint(0, width - 1),random.randint(0,height-1))
    r_of_shooting_ball = 6

    for ball in balls:
        tolerance = r_of_shooting_ball + ball["radius"]
        print(tolerance)
        positions = shoot_for_correct_trajectory(start_pos,ball['center'], k_m,g, tolerance)
        trail = []
        for pos in positions:
            frame = image.copy()
            for past_pos in trail:
                cv2.circle(frame, (int(past_pos[0]), int(past_pos[1])), 2, (255,255,0), -1)
            cv2.circle(frame, (int(pos[0]), int(pos[1])), r_of_shooting_ball, (255, 0, 0), -1)
            trail.append(pos.copy())
            cv2.imshow("Trajectory Animation", frame)
            cv2.waitKey(20)
    cv2.destroyAllWindows()

if __name__ == "__main__":
    image_path = "Task1/3.jpg"
    k_m = 0.0001
    g = -9.8
    animate(image_path,k_m,g)

    


