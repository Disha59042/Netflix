"""
Netflix Data Analysis Project
-------------------------------
This script performs comprehensive data cleaning, exploratory data analysis,
visualization, and basic machine learning on Netflix dataset.

Compatible with Windows, Linux, and macOS
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
import os
from pathlib import Path

warnings.filterwarnings('ignore')

sns.set_style("whitegrid")
plt.rcParams['figure.figsize'] = (12, 6)
plt.rcParams['font.size'] = 10

print("="*70)
print("NETFLIX DATA ANALYSIS PROJECT")
print("="*70)


print("\n[STEP 1] Loading Dataset...")

script_dir = Path(__file__).parent.absolute()

possible_paths = [
    script_dir / "netflix1.csv",  
    script_dir.parent / "data" / "netflix1.csv", 
    script_dir.parent / "netflix1.csv", 
    Path("netflix1.csv"),  
    Path("data/netflix1.csv"),  
]

csv_path = None
for path in possible_paths:
    if path.exists():
        csv_path = path
        break

if csv_path is None:
    print("\n ERROR: Could not find netflix1.csv")
    print("\nPlease ensure netflix1.csv is in one of these locations:")
    for path in possible_paths:
        print(f"  - {path}")
    print("\nOr provide the full path to your CSV file:")
    csv_path = input("Enter path to netflix1.csv: ").strip().strip('"').strip("'")
    csv_path = Path(csv_path)
    
    if not csv_path.exists():
        print("\n File not found. Exiting.")
        exit(1)

print(f"✓ Found dataset at: {csv_path}")
data = pd.read_csv(csv_path)

print(f"✓ Dataset loaded successfully!")
print(f"  Total records: {len(data)}")
print(f"  Total columns: {len(data.columns)}")

# Display first few rows
print("\nFirst 5 rows of the dataset:")
print(data.head())


print("\n[STEP 2] Exploring Dataset...")
print("\nDataset Information:")
print(data.info())

print("\nDataset Statistics:")
print(data.describe())

print("\nMissing Values:")
print(data.isnull().sum())

print("\nColumn Names:")
print(data.columns.tolist())


print("\n[STEP 3] Cleaning Dataset...")

duplicates = data.duplicated().sum()
print(f"  Duplicate rows found: {duplicates}")
if duplicates > 0:
    data = data.drop_duplicates()
    print(f"  ✓ Removed {duplicates} duplicate rows")

data['date_added'] = pd.to_datetime(data['date_added'], errors='coerce')
print("  ✓ Converted 'date_added' to datetime format")


data['year_added'] = data['date_added'].dt.year
data['month_added'] = data['date_added'].dt.month
data['day_added'] = data['date_added'].dt.day
print("  ✓ Extracted year, month, and day from 'date_added'")

print(f"\n  Final dataset shape: {data.shape}")
print("  ✓ Data cleaning completed!")

output_dir = script_dir / "output"
output_dir.mkdir(exist_ok=True)
print(f"\n  Output directory: {output_dir}")

print("\n[STEP 4] Performing Exploratory Data Analysis...")

plot_files = []

print("\n  → Creating Visualization 1: Content Distribution")
type_counts = data['type'].value_counts()

fig, axes = plt.subplots(1, 2, figsize=(14, 6))

sns.barplot(x=type_counts.index, y=type_counts.values, palette='Set2', ax=axes[0])
axes[0].set_title('Content Distribution - Bar Chart', fontsize=14, fontweight='bold')
axes[0].set_xlabel('Content Type', fontsize=12)
axes[0].set_ylabel('Count', fontsize=12)
for i, v in enumerate(type_counts.values):
    axes[0].text(i, v + 50, str(v), ha='center', fontweight='bold')

colors = ['#FF6B6B', '#4ECDC4']
axes[1].pie(type_counts.values, labels=type_counts.index, autopct='%1.1f%%', 
            startangle=90, colors=colors, textprops={'fontsize': 12, 'fontweight': 'bold'})
axes[1].set_title('Content Distribution - Pie Chart', fontsize=14, fontweight='bold')

plt.tight_layout()
plot1_path = output_dir / 'plot1_content_distribution.png'
plt.savefig(plot1_path, dpi=300, bbox_inches='tight')
plot_files.append(plot1_path)
plt.close()
print(f"    ✓ Saved: {plot1_path.name}")

print("  → Creating Visualization 2: Rating Distribution")
rating_counts = data['rating'].value_counts()

fig, axes = plt.subplots(1, 2, figsize=(16, 6))

axes[0].bar(rating_counts.index, rating_counts.values, color='steelblue', edgecolor='black')
axes[0].set_title('Rating Frequency on Netflix', fontsize=14, fontweight='bold')
axes[0].set_xlabel('Rating Type', fontsize=12)
axes[0].set_ylabel('Frequency', fontsize=12)
axes[0].tick_params(axis='x', rotation=45)
plt.setp(axes[0].xaxis.get_majorticklabels(), rotation=45, ha='right')

top_ratings = rating_counts.head(8)
colors_palette = plt.cm.Set3(range(len(top_ratings)))
axes[1].pie(top_ratings.values, labels=top_ratings.index, autopct='%1.1f%%', 
            startangle=90, colors=colors_palette, textprops={'fontsize': 10})
axes[1].set_title('Top 8 Ratings Distribution', fontsize=14, fontweight='bold')

plt.tight_layout()
plot2_path = output_dir / 'plot2_rating_distribution.png'
plt.savefig(plot2_path, dpi=300, bbox_inches='tight')
plot_files.append(plot2_path)
plt.close()
print(f"    ✓ Saved: {plot2_path.name}")


print("  → Creating Visualization 3: Top 10 Countries")
top_countries = data['country'].value_counts().head(10)

plt.figure(figsize=(12, 6))
bars = plt.bar(range(len(top_countries)), top_countries.values, color='coral', edgecolor='black')
plt.xlabel('Country', fontsize=12, fontweight='bold')
plt.ylabel('Number of Titles', fontsize=12, fontweight='bold')
plt.title('Top 10 Countries with Most Content on Netflix', fontsize=14, fontweight='bold')
plt.xticks(range(len(top_countries)), top_countries.index, rotation=45, ha='right')

for i, bar in enumerate(bars):
    height = bar.get_height()
    plt.text(bar.get_x() + bar.get_width()/2., height,
             f'{int(height)}', ha='center', va='bottom', fontweight='bold')

plt.tight_layout()
plot3_path = output_dir / 'plot3_top_countries.png'
plt.savefig(plot3_path, dpi=300, bbox_inches='tight')
plot_files.append(plot3_path)
plt.close()
print(f"    ✓ Saved: {plot3_path.name}")


print("  → Creating Visualization 4: Monthly Releases")
monthly_movie = data[data['type'] == 'Movie']['month_added'].value_counts().sort_index()
monthly_tv = data[data['type'] == 'TV Show']['month_added'].value_counts().sort_index()

plt.figure(figsize=(14, 6))
months = ['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun', 'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec']

plt.plot(monthly_movie.index, monthly_movie.values, marker='o', linewidth=2, 
         markersize=8, label='Movies', color='#FF6B6B')
plt.plot(monthly_tv.index, monthly_tv.values, marker='s', linewidth=2, 
         markersize=8, label='TV Shows', color='#4ECDC4')

plt.xlabel('Month', fontsize=12, fontweight='bold')
plt.ylabel('Number of Releases', fontsize=12, fontweight='bold')
plt.title('Monthly Releases of Movies and TV Shows on Netflix', fontsize=14, fontweight='bold')
plt.xticks(range(1, 13), months)
plt.legend(fontsize=11)
plt.grid(True, alpha=0.3)

plt.tight_layout()
plot4_path = output_dir / 'plot4_monthly_releases.png'
plt.savefig(plot4_path, dpi=300, bbox_inches='tight')
plot_files.append(plot4_path)
plt.close()
print(f"    ✓ Saved: {plot4_path.name}")

print("  → Creating Visualization 5: Yearly Releases")
yearly_movie = data[data['type'] == 'Movie']['year_added'].value_counts().sort_index()
yearly_tv = data[data['type'] == 'TV Show']['year_added'].value_counts().sort_index()

plt.figure(figsize=(14, 6))
plt.plot(yearly_movie.index, yearly_movie.values, marker='o', linewidth=2, 
         markersize=8, label='Movies', color='#FF6B6B')
plt.plot(yearly_tv.index, yearly_tv.values, marker='s', linewidth=2, 
         markersize=8, label='TV Shows', color='#4ECDC4')

plt.xlabel('Year', fontsize=12, fontweight='bold')
plt.ylabel('Number of Releases', fontsize=12, fontweight='bold')
plt.title('Yearly Releases of Movies and TV Shows on Netflix', fontsize=14, fontweight='bold')
plt.legend(fontsize=11)
plt.grid(True, alpha=0.3)

plt.tight_layout()
plot5_path = output_dir / 'plot5_yearly_releases.png'
plt.savefig(plot5_path, dpi=300, bbox_inches='tight')
plot_files.append(plot5_path)
plt.close()
print(f"    ✓ Saved: {plot5_path.name}")


# VISUALIZATION : Top 10 Movie Genres

print("  → Creating Visualization 6: Top Movie Genres")
movie_genres = data[data['type'] == 'Movie']['listed_in'].value_counts().head(10)

plt.figure(figsize=(12, 7))
bars = plt.barh(range(len(movie_genres)), movie_genres.values, color='#95E1D3', edgecolor='black')
plt.yticks(range(len(movie_genres)), movie_genres.index)
plt.xlabel('Frequency', fontsize=12, fontweight='bold')
plt.ylabel('Genre', fontsize=12, fontweight='bold')
plt.title('Top 10 Popular Movie Genres on Netflix', fontsize=14, fontweight='bold')

# Add value labels
for i, bar in enumerate(bars):
    width = bar.get_width()
    plt.text(width, bar.get_y() + bar.get_height()/2., 
             f'{int(width)}', ha='left', va='center', fontweight='bold', fontsize=10)

plt.tight_layout()
plot6_path = output_dir / 'plot6_movie_genres.png'
plt.savefig(plot6_path, dpi=300, bbox_inches='tight')
plot_files.append(plot6_path)
plt.close()
print(f"    ✓ Saved: {plot6_path.name}")

print("  → Creating Visualization 7: Top TV Show Genres")
tv_genres = data[data['type'] == 'TV Show']['listed_in'].value_counts().head(10)

plt.figure(figsize=(12, 7))
bars = plt.barh(range(len(tv_genres)), tv_genres.values, color='#F38181', edgecolor='black')
plt.yticks(range(len(tv_genres)), tv_genres.index)
plt.xlabel('Frequency', fontsize=12, fontweight='bold')
plt.ylabel('Genre', fontsize=12, fontweight='bold')
plt.title('Top 10 Popular TV Show Genres on Netflix', fontsize=14, fontweight='bold')

# Add value labels
for i, bar in enumerate(bars):
    width = bar.get_width()
    plt.text(width, bar.get_y() + bar.get_height()/2., 
             f'{int(width)}', ha='left', va='center', fontweight='bold', fontsize=10)

plt.tight_layout()
plot7_path = output_dir / 'plot7_tv_genres.png'
plt.savefig(plot7_path, dpi=300, bbox_inches='tight')
plot_files.append(plot7_path)
plt.close()
print(f"    ✓ Saved: {plot7_path.name}")

print("  → Creating Visualization 8: Top 15 Directors")

top_directors = data[data['director'] != 'Not Given']['director'].value_counts().head(15)

plt.figure(figsize=(12, 8))
bars = plt.barh(range(len(top_directors)), top_directors.values, color='#A8DADC', edgecolor='black')
plt.yticks(range(len(top_directors)), top_directors.index, fontsize=10)
plt.xlabel('Number of Titles', fontsize=12, fontweight='bold')
plt.ylabel('Director', fontsize=12, fontweight='bold')
plt.title('Top 15 Directors with Most Titles on Netflix', fontsize=14, fontweight='bold')

for i, bar in enumerate(bars):
    width = bar.get_width()
    plt.text(width, bar.get_y() + bar.get_height()/2., 
             f'{int(width)}', ha='left', va='center', fontweight='bold', fontsize=9)

plt.tight_layout()
plot8_path = output_dir / 'plot8_top_directors.png'
plt.savefig(plot8_path, dpi=300, bbox_inches='tight')
plot_files.append(plot8_path)
plt.close()
print(f"    ✓ Saved: {plot8_path.name}")

print("  → Creating Visualization 9: Content Growth Over Time")
content_by_year = data.groupby(['year_added', 'type']).size().unstack(fill_value=0)

plt.figure(figsize=(14, 6))
content_by_year.plot(kind='area', stacked=True, color=['#FF6B6B', '#4ECDC4'], alpha=0.7)
plt.xlabel('Year', fontsize=12, fontweight='bold')
plt.ylabel('Number of Titles', fontsize=12, fontweight='bold')
plt.title('Content Growth on Netflix Over Time (Stacked Area)', fontsize=14, fontweight='bold')
plt.legend(title='Content Type', fontsize=11)
plt.grid(True, alpha=0.3)

plt.tight_layout()
plot9_path = output_dir / 'plot9_content_growth.png'
plt.savefig(plot9_path, dpi=300, bbox_inches='tight')
plot_files.append(plot9_path)
plt.close()
print(f"    ✓ Saved: {plot9_path.name}")

print(f"\n  ✓ All {len(plot_files)} visualizations created successfully!")


print("\n[STEP 5] Building Machine Learning Model...")

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

ml_data = data[['release_year', 'rating', 'type']].dropna()

le_rating = LabelEncoder()
ml_data['rating_encoded'] = le_rating.fit_transform(ml_data['rating'])

X = ml_data[['release_year', 'rating_encoded']]
y = ml_data['type']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

clf = RandomForestClassifier(n_estimators=100, random_state=42)
clf.fit(X_train, y_train)

y_pred = clf.predict(X_test)

accuracy = accuracy_score(y_test, y_pred)
print(f"\n  Model Accuracy: {accuracy*100:.2f}%")
print("\n  Classification Report:")
print(classification_report(y_test, y_pred))

cm = confusion_matrix(y_test, y_pred)
plt.figure(figsize=(8, 6))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
            xticklabels=['Movie', 'TV Show'], 
            yticklabels=['Movie', 'TV Show'])
plt.title('Confusion Matrix - Content Type Prediction', fontsize=14, fontweight='bold')
plt.ylabel('Actual', fontsize=12, fontweight='bold')
plt.xlabel('Predicted', fontsize=12, fontweight='bold')
plt.tight_layout()

plot10_path = output_dir / 'plot10_confusion_matrix.png'
plt.savefig(plot10_path, dpi=300, bbox_inches='tight')
plot_files.append(plot10_path)
plt.close()
print(f"\n  ✓ Saved confusion matrix: {plot10_path.name}")

print("\n[STEP 6] Generating Summary Report...")

summary = {
    'Total Records': len(data),
    'Total Movies': len(data[data['type'] == 'Movie']),
    'Total TV Shows': len(data[data['type'] == 'TV Show']),
    'Total Countries': data['country'].nunique(),
    'Total Ratings': data['rating'].nunique(),
    'Most Common Rating': data['rating'].mode()[0],
    'Top Country': data['country'].value_counts().index[0],
    'Oldest Content': int(data['release_year'].min()),
    'Newest Content': int(data['release_year'].max()),
    'ML Model Accuracy': f"{accuracy*100:.2f}%"
}

print("\n" + "="*70)
print("SUMMARY REPORT")
print("="*70)
for key, value in summary.items():
    print(f"  {key:<25}: {value}")
print("="*70)


print("\n" + "="*70)
print("ANALYSIS COMPLETED SUCCESSFULLY!")
print("="*70)
print(f"\nTotal visualizations created: {len(plot_files)}")
print(f"\nAll files saved to: {output_dir}")
print("\nGenerated files:")
for i, plot in enumerate(plot_files, 1):
    print(f"  {i}. {plot.name}")

print("\n✓ Analysis complete! All results have been saved.")
print("="*70)