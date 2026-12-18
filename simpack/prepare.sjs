// SPDX-License-Identifier: Apache-2.0
// SIMPACK 2021x. Work on a run-local copy of the train and its module.
function stateFields(path) {
    var file = new File(path);
    file.open(File.READ_ONLY);
    var lines = file.read().split("\n");
    file.close();

    // Retain the complete state values, including SIMPACK's internal fields.
    var fields = [];
    for (var i = 0; i < lines.length; ++i) {
        var field = lines[i].split("!")[0].replace(/\s/g, "");
        if (field.indexOf("stset.") === 0) fields.push(field);
    }
    if (fields.length !== 437) throw new Error("Expected 437 equilibrium fields in " + path);
    return fields.sort().join("\n");
}

function verifyState(model, path, equilibrium) {
    model.exportStateFile(path);
    if (stateFields(path) !== equilibrium) {
        throw new Error("Rolling equilibrium changed in " + path);
    }
}

function main(args) {
    var model = null;
    try {
        if (args.length !== 3 || !File.isFile(args[0]) || !File.isFile(args[1])) {
            throw new Error("Expected train.spck, equilibrium.spckst and a new output model path");
        }
        var target = new File(args[2]);
        if (target.exists || target.path !== new File(args[0]).path) {
            throw new Error("Place the new output model beside the train in the run directory");
        }
        var equilibrium = stateFields(args[1]);
        model = Spck.openModel(args[0]);
        model.importStateFile(args[1]);

        // Fig. 8. Five fixed 1 ms integration steps per Realtime exchange.
        var settings = model.slv.active.val;
        settings.integ.type.src = 5;
        settings.integ.fix.h.src = 0.001;
        settings.rt.enable.src = 1;
        settings.rt.stepsize.src = 0.005;
        settings.rt.animation.enable.src = 0;
        settings.compat.solver.src = 0;
        settings.integ.fix.type.src = 3;  // FixBDF
        verifyState(model, args[2] + ".imported.spckst", equilibrium);
        model.saveAs(args[2]);
        model.close();
        model = null;

        model = Spck.openModel(args[2]);
        settings = model.slv.active.val;
        if (settings.integ.type.val != 5 || settings.integ.fix.type.val != 3 ||
            settings.integ.fix.h.val != 0.001 || settings.compat.solver.val != 0 ||
            settings.rt.stepsize.val != 0.005 || !settings.rt.enable.val || settings.rt.animation.enable.val) {
            throw new Error("The saved model has unexpected Realtime or FixBDF settings");
        }
        verifyState(model, args[2] + ".reopened.spckst", equilibrium);
        model.close();
        return 0;
    } catch (error) {
        print("Model preparation failed. " + error);
        if (model) model.close();
        return 1;
    }
}
