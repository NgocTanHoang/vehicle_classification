
# Dataset Audit Report

## Dataset Overview

- Total Images: 12359
- Total Classes: 8
- Augmented Images: 2611

## Image Integrity

- Corrupted Images: 0
- Small Files: 19

## Duplicate Analysis

- Duplicate Remove Candidates: 1073
- Manual Review Duplicates: 2

## Label Quality

- Taxi and Car have semantic overlap.
- Recommended action: merge taxi into car.

## Cleaning Recommendations

### Classes to Keep

- bus
- ambulance
- fire_truck
- bicycle
- car
- motorcycle
- truck

### Classes to Merge

- taxi -> car

### Files to Remove

- Duplicate candidates
- Corrupted files
- Unreadable files

### Files Requiring Review

- Cross-class duplicates
- Small file size images

## Important Notes

- Do not modify raw dataset.
- Create cleaned dataset in data/processed.
- Keep augmented images out of validation and test sets.
- Use stratified split during preprocessing.
