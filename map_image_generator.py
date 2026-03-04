import osmnx as ox
import matplotlib.pyplot as plt

### Denna fil hämtar data från OpenStreetMap för Amsterdam, renderar en karta med olika lager (vägar, byggnader, vatten, grönområden)
### och sparar som PNG fil.

place_name = "Amsterdam" # Eller "Amsterdam" för mycket vatten/kanaler
dist = 2000 

# 1. Hämta de tre olika lagren
roads = ox.features_from_address(place_name, dist=dist, tags={"highway": True})
buildings = ox.features_from_address(place_name, dist=dist, tags={"building": True})
# Vi hämtar både naturligt vatten (sjöar) och vattenvägar (kanaler/åar)
water = ox.features_from_address(place_name, dist=dist, tags={"natural": "water", "waterway": True})
# Parker, gräsytor och naturliga grönområden
green = ox.features_from_address(place_name, dist=dist, tags={
    "leisure": ["park", "garden", "playground"],
    "landuse": ["grass", "meadow", "recreation_ground", "village_green", "allotments", "residential"],
    "natural": ["grassland", "wood", "tree_group"]
})

# Uppdaterad rendering utan noder/cirklar
fig, ax = plt.subplots(figsize=(20, 20), facecolor='#222222')

# Filtrera så vi bara ritar polygoner/linjer, inte enstaka punkter
roads[roads.geometry.type.isin(['LineString', 'MultiLineString', 'Polygon', 'MultiPolygon'])].plot(
    ax=ax, color="#BDA5A5", alpha=1.0, zorder=3
)

buildings[buildings.geometry.type.isin(['Polygon', 'MultiPolygon'])].plot(
    ax=ax, color="#E2A16C", alpha=1.0, zorder=4
)

if not green.empty:
    green[green.geometry.type.isin(['Polygon', 'MultiPolygon'])].plot(
        ax=ax, color="#228B22", alpha=1.0, zorder=1
    )

if not water.empty:
    water[water.geometry.type.isin(['Polygon', 'MultiPolygon', 'LineString'])].plot(
        ax=ax, color="#0084FF", alpha=1.0, zorder=2
    )

ax.set_axis_off()
# Viktigt: Se till att vi inte har några marginaler som lägger till vitt utrymme
plt.subplots_adjust(top=1, bottom=0, right=1, left=0, hspace=0, wspace=0)
plt.margins(0,0)

plt.savefig("resources/mega_map_clean.png", dpi=800, bbox_inches='tight', pad_inches=0)