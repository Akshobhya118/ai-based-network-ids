"""
app.py
-------
Flask web dashboard for the AI-Based Network Intrusion Detection System.
Lets a user manually enter network traffic parameters and get a real-time
threat classification (Normal / Suspicious / Malicious).
"""

from flask import Flask, render_template, request
from predict import predict_single

app = Flask(__name__)

PROTOCOL_OPTIONS = ["tcp", "udp", "icmp"]
FLAG_OPTIONS = ["SF", "S0", "REJ", "RSTR", "RSTO", "SH", "S1", "S2", "S3", "OTH"]
SERVICE_OPTIONS = ["http", "ftp_data", "private", "smtp", "other", "domain_u",
                    "ftp", "telnet", "finger", "eco_i"]


@app.route("/", methods=["GET", "POST"])
def index():
    result = None
    error = None

    if request.method == "POST":
        try:
            record = {
                "duration": float(request.form.get("duration", 0)),
                "protocol_type": request.form.get("protocol_type", "tcp"),
                "service": request.form.get("service", "http"),
                "flag": request.form.get("flag", "SF"),
                "src_bytes": float(request.form.get("src_bytes", 0)),
                "dst_bytes": float(request.form.get("dst_bytes", 0)),
                "land": int(request.form.get("land", 0)),
                "wrong_fragment": float(request.form.get("wrong_fragment", 0)),
                "urgent": float(request.form.get("urgent", 0)),
                "hot": float(request.form.get("hot", 0)),
                "num_failed_logins": float(request.form.get("num_failed_logins", 0)),
                "logged_in": int(request.form.get("logged_in", 0)),
                "num_compromised": float(request.form.get("num_compromised", 0)),
                "root_shell": int(request.form.get("root_shell", 0)),
                "su_attempted": int(request.form.get("su_attempted", 0)),
                "num_root": float(request.form.get("num_root", 0)),
                "num_file_creations": float(request.form.get("num_file_creations", 0)),
                "num_shells": float(request.form.get("num_shells", 0)),
                "num_access_files": float(request.form.get("num_access_files", 0)),
                "num_outbound_cmds": 0,
                "is_host_login": 0,
                "is_guest_login": int(request.form.get("is_guest_login", 0)),
                "count": float(request.form.get("count", 1)),
                "srv_count": float(request.form.get("srv_count", 1)),
                "serror_rate": float(request.form.get("serror_rate", 0)),
                "srv_serror_rate": float(request.form.get("srv_serror_rate", 0)),
                "rerror_rate": float(request.form.get("rerror_rate", 0)),
                "srv_rerror_rate": float(request.form.get("srv_rerror_rate", 0)),
                "same_srv_rate": float(request.form.get("same_srv_rate", 1)),
                "diff_srv_rate": float(request.form.get("diff_srv_rate", 0)),
                "srv_diff_host_rate": float(request.form.get("srv_diff_host_rate", 0)),
                "dst_host_count": float(request.form.get("dst_host_count", 255)),
                "dst_host_srv_count": float(request.form.get("dst_host_srv_count", 255)),
                "dst_host_same_srv_rate": float(request.form.get("dst_host_same_srv_rate", 1)),
                "dst_host_diff_srv_rate": float(request.form.get("dst_host_diff_srv_rate", 0)),
                "dst_host_same_src_port_rate": float(request.form.get("dst_host_same_src_port_rate", 0)),
                "dst_host_srv_diff_host_rate": float(request.form.get("dst_host_srv_diff_host_rate", 0)),
                "dst_host_serror_rate": float(request.form.get("dst_host_serror_rate", 0)),
                "dst_host_srv_serror_rate": float(request.form.get("dst_host_srv_serror_rate", 0)),
                "dst_host_rerror_rate": float(request.form.get("dst_host_rerror_rate", 0)),
                "dst_host_srv_rerror_rate": float(request.form.get("dst_host_srv_rerror_rate", 0)),
            }
            result = predict_single(record)
        except Exception as exc:
            error = f"Prediction failed: {exc}"

    return render_template(
        "index.html",
        result=result,
        error=error,
        protocol_options=PROTOCOL_OPTIONS,
        flag_options=FLAG_OPTIONS,
        service_options=SERVICE_OPTIONS,
    )


if __name__ == "__main__":
    app.run(debug=True, host="0.0.0.0", port=5000)
