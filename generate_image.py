import numpy as np
import matplotlib.pyplot as plt
from PIL import Image

def check_collision(x, y, radius, existing_balls):
    """
    Check if a new ball collides with any existing balls
    
    Returns True if there is a collision, False otherwise
    """
    for ball in existing_balls:
        # Calculate distance between centers
        distance = np.sqrt((x - ball['x'])**2 + (y - ball['y'])**2)
        # If distance is less than sum of radii, we have a collision
        if distance < (radius + ball['radius']) + 30:
            return True
    return False

def generate_random_balls(n, min_radius, max_radius, filename='Final1/generated_test_image.jpg'):
    """
    Generate n random non-intersecting balls with radii between min_radius and max_radius
    
    Parameters:
    n (int): Number of balls to generate
    min_radius (float): Minimum radius for the balls
    max_radius (float): Maximum radius for the balls
    filename (str): Name of the output JPG file
    """
    
    # Define dimensions
    width = 720
    height = 480
    
    # Create figure with specific pixel size
    fig_width = width / 100  # Convert pixels to inches
    fig_height = height / 100
    fig, ax = plt.subplots(figsize=(fig_width, fig_height))
    
    # Set the plot limits
    ax.set_xlim(0, width)
    ax.set_ylim(0, height)
    
    # List to store successfully placed balls
    existing_balls = []
    
    # Try to place each ball
    for _ in range(n):
        attempts = 0
        ball_placed = False
        max_attempts = 1000
        
        while attempts < max_attempts and not ball_placed:
            # Generate random radius
            radius = np.random.uniform(min_radius, max_radius)
            
            # Generate random position ensuring the ball stays within bounds
            x = np.random.uniform(radius, width - radius)
            y = np.random.uniform(radius, height - radius)
            
            # Check for collisions with existing balls
            if not check_collision(x, y, radius, existing_balls):
                # Generate random color
                color = np.random.rand(3,)
                
                # Create and add the circle
                circle = plt.Circle((x, y), radius, color=color, alpha=0.6)
                ax.add_patch(circle)
                
                # Add ball to our list
                existing_balls.append({'x': x, 'y': y, 'radius': radius})
                ball_placed = True
            
            attempts += 1
        
        if not ball_placed:
            print(f"Warning: Could only place {len(existing_balls)} balls out of {n} requested")
            break
    
    # Set equal aspect ratio to ensure circles appear circular
    ax.set_aspect('equal')
    
    # Remove axes for cleaner look
    ax.set_xticks([])
    ax.set_yticks([])
    
    # Set white background
    ax.set_facecolor('white')
    fig.patch.set_facecolor('white')
    
    # Save to JPG file
    plt.savefig(filename, format='jpg', dpi=100, bbox_inches='tight', pad_inches=0)
    plt.close()
    
    return len(existing_balls)

def crop_left(filename, output_filename, crop_pixels):
    """
    Crop the left edge of an image by a given number of pixels.
    
    Parameters:
    filename (str): Path to the original image.
    output_filename (str): Path to save the cropped image.
    crop_pixels (int): Number of pixels to remove from the left.
    """
    img = Image.open(filename)
    width, height = img.size
    
    # Ensure crop doesn't exceed image width
    crop_pixels = min(crop_pixels, width)
    
    # Crop (left, upper, right, lower)
    cropped_img = img.crop((crop_pixels, 0, width, height))
    
    # Save cropped image
    cropped_img.save(output_filename, format="JPEG")

# Example usage (with adjusted radius values for pixel dimensions):
balls_placed = generate_random_balls(n=10, min_radius=20, max_radius=35)
crop_left('Final1/generated_test_image.jpg', 'Final1/generated_test_image.jpg', 10)
