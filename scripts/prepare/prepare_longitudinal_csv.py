import os
import argparse
import pandas as pd

from tqdm import tqdm

# ...
# ...
# ...

if __name__ == '__main__':

    parser = argparse.ArgumentParser()
    parser.add_argument('--dataset_csv', type=str, required=True)
    parser.add_argument('--output_path', type=str, required=True)
    args = parser.parse_args()

    df = pd.read_csv(args.dataset_csv)
    data = []

    for subject_id in tqdm(df.subject_id.unique()):
        subject_df = df[ df.subject_id == subject_id ].sort_values('months_to_screening', ascending=True)

        for i in range(len(subject_df)):
            for j in range(i+1, len(subject_df)):
                
                s_rec = subject_df.iloc[i]
                e_rec = subject_df.iloc[j]
                record = { 'subject_id': s_rec.subject_id, 'sex': s_rec.sex, 'split': s_rec.split }
                remaining_columns = set(df.columns).difference(set(record.keys()))
                for column in remaining_columns:
                    record[f'starting_{column}'] = s_rec[column]
                    record[f'followup_{column}'] = e_rec[column]
                    
                data.append(record)

    csv_B = pd.DataFrame(data)
    csv_B.to_csv(os.path.join(args.output_path), index=False)