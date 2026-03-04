from PIL import Image

### Enkel crop-fil för att manuellt trimma bort delar av en bild (karta).

# Höj gränsen för att tillåta din mega-karta
Image.MAX_IMAGE_PIXELS = None

INPUT = "resources/mega_map_clean.png"
OUTPUT = "resources/mega_map_cropped.png"

img = Image.open(INPUT)
width, height = img.size
print(f"Original size: {width} x {height}")

# Width: crop to 3000 -> 9000
left = 2500
right = 10500

# Height: crop 1500 from top and bottom
top = 2000
bottom = height - 2000

print(f"Crop box: left={left}, top={top}, right={right}, bottom={bottom}")

cropped = img.crop((left, top, right, bottom))
print(f"Cropped size: {cropped.width} x {cropped.height}")

cropped.save(OUTPUT)
print(f"Saved to {OUTPUT}")
