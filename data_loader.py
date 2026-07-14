"""
data_loader.py
---------------
Loads the NSL-KDD dataset (KDDTrain+ / KDDTest+) and assigns proper
column names, since the raw files ship without headers.
"""

import pandas as pd

# Official NSL-KDD feature names (41 features + label + difficulty score)
COLUMN_NAMES = [
    "duration", "protocol_type", "service", "flag", "src_bytes", "dst_bytes",
    "land", "wrong_fragment", "urgent", "hot", "num_failed_logins", "logged_in",
    "num_compromised", "root_shell", "su_attempted", "num_root",
    "num_file_creations", "num_shells", "num_access_files", "num_outbound_cmds",
    "is_host_login", "is_guest_login", "count", "srv_count", "serror_rate",
    "srv_serror_rate", "rerror_rate", "srv_rerror_rate", "same_srv_rate",
    "diff_srv_rate", "srv_diff_host_rate", "dst_host_count", "dst_host_srv_count",
    "dst_host_same_srv_rate", "dst_host_diff_srv_rate",
    "dst_host_same_src_port_rate", "dst_host_srv_diff_host_rate",
    "dst_host_serror_rate", "dst_host_srv_serror_rate", "dst_host_rerror_rate",
    "dst_host_srv_rerror_rate", "label", "difficulty",
]

# Maps each raw NSL-KDD attack label to a 3-class threat category
ATTACK_CATEGORY_MAP = {
    "normal": "Normal",

    # DoS attacks -> Malicious
    "neptune": "Malicious", "smurf": "Malicious", "back": "Malicious",
    "teardrop": "Malicious", "pod": "Malicious", "land": "Malicious",
    "apache2": "Malicious", "udpstorm": "Malicious", "processtable": "Malicious",
    "mailbomb": "Malicious",

    # Probe attacks -> Suspicious
    "satan": "Suspicious", "ipsweep": "Suspicious", "nmap": "Suspicious",
    "portsweep": "Suspicious", "mscan": "Suspicious", "saint": "Suspicious",

    # R2L attacks -> Malicious
    "guess_passwd": "Malicious", "ftp_write": "Malicious", "imap": "Malicious",
    "phf": "Malicious", "multihop": "Malicious", "warezmaster": "Malicious",
    "warezclient": "Malicious", "spy": "Malicious", "xlock": "Malicious",
    "xsnoop": "Malicious", "snmpguess": "Malicious", "snmpgetattack": "Malicious",
    "httptunnel": "Malicious", "sendmail": "Malicious", "named": "Malicious",
    "worm": "Malicious",

    # U2R attacks -> Malicious
    "buffer_overflow": "Malicious", "loadmodule": "Malicious",
    "rootkit": "Malicious", "perl": "Malicious", "sqlattack": "Malicious",
    "xterm": "Malicious", "ps": "Malicious",
}


def load_dataset(path: str) -> pd.DataFrame:
    """Load a raw NSL-KDD .txt/.csv file and attach proper column names."""
    df = pd.read_csv(path, names=COLUMN_NAMES, header=None)
    return df


def add_threat_category(df: pd.DataFrame) -> pd.DataFrame:
    """
    Maps the raw 'label' column (40+ specific attack types) into a
    3-class threat category: Normal, Suspicious, Malicious.
    Unknown/unseen labels (can appear in the test set) default to 'Malicious'
    since an unrecognized traffic pattern should be treated cautiously.
    """
    df = df.copy()
    df["threat_category"] = df["label"].map(ATTACK_CATEGORY_MAP).fillna("Malicious")
    return df


if __name__ == "__main__":
    train_df = load_dataset("data/KDDTrain+.txt")
    train_df = add_threat_category(train_df)
    print("Train shape:", train_df.shape)
    print(train_df["threat_category"].value_counts())
