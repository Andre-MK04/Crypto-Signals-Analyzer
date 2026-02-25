from pndinit import threading, gen_signals, timing, app, db, Signals, jsonify

threading.Thread(target=gen_signals).start()
timing.log("Finished")

@app.route("/regen")
def regen():
    threading.Thread(target=gen_signals).start()
    return "Finished Generating Signals."

@app.route('/output', methods=['GET', 'POST'])
def output():
    try:
        response = []
        setup = db.query(Signals).all()
        for pair in setup:
            pair.direction = "Neutral"
        response.append({
            "pair": pair.pair,
            "price": pair.price,
            'signal': pair.direction
        })
        return jsonify(response)
    except Exception as e:
        print(e)
        return "DB Query Fail"