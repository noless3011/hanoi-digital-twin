using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using UnityEngine;

/// <summary>A compact export of the Lane Editor's road graph, for simulators, plus the export camera.
/// Road points are [x, z] in metres on the ground plane (Unity x and z; y is up and dropped), rounded to 1 mm.
/// The camera block ("image", "camera", "image_points", "world_points") is identical to the camera lane
/// layout's and stays in full 3D Unity coordinates.
/// Nodes are referred to by their index in "nodes". Each lane lists the nodes it passes through in travel
/// order, with the lane's left and right edge at each of them (edges are per lane: width and direction
/// differ between lanes sharing a node). Between two consecutive nodes a lane is straight, so its
/// centre line and edges can be linearly interpolated.</summary>
public static class LaneGraphExport
{
    public const string Schema = "lane-graph";
    public const int Version = 1;
    private const float ExitRadiusM = 5f;

    public static string DefaultPath(LaneEditor editor) =>
        Path.Combine(Application.streamingAssetsPath, "Traffic", editor.gameObject.scene.name + ".lane-graph.json");

    public static Dictionary<string, object> Build(LaneEditor editor)
    {
        if (editor == null) throw new ArgumentNullException(nameof(editor));
        var lanes = editor.LaneStrips.Where(l => l != null && l.sections != null && l.sections.Count >= 2).ToList();
        if (lanes.Count == 0) throw new InvalidOperationException("The Lane Editor has no lane with at least two nodes.");

        var nodes = editor.Nodes.ToList();
        var index = new Dictionary<string, int>();
        for (int i = 0; i < nodes.Count; i++) index[nodes[i].id] = i;
        var world = nodes.Select(n => editor.transform.TransformPoint(n.position)).ToList();

        var laneOut = new List<object>();
        foreach (var lane in lanes)
        {
            var frames = RoadMeshGeometry.Frames(editor, lane);
            var ids = new List<object>(); var left = new List<object>(); var right = new List<object>();
            float length = 0;
            for (int i = 0; i < lane.sections.Count; i++)
            {
                string id = lane.sections[i]?.nodeId;
                if (id == null || !index.TryGetValue(id, out int node))
                    throw new InvalidOperationException("Lane '" + lane.name + "' refers to a missing node.");
                ids.Add(node);
                left.Add(P(frames[i].left)); right.Add(P(frames[i].right));
                if (i > 0) length += Vector3.Distance(frames[i - 1].center, frames[i].center);
            }
            laneOut.Add(TrafficJson.Obj("name", lane.name, "width", R(lane.width), "length", R(length),
                "nodes", ids, "left", left, "right", right));
        }

        var lights = editor.TrafficLights.Where(t => t != null).Select(t => (object)TrafficJson.Obj(
            "name", t.name,
            "a", P(editor.transform.TransformPoint(t.start)), "b", P(editor.transform.TransformPoint(t.end)),
            "red_s", R(t.redDurationS), "green_s", R(t.greenDurationS), "offset_s", R(t.cycleOffsetS))).ToList();

        float groundY = world.Count > 0 ? world.Average(p => p.y) : 0;
        var graph = TrafficJson.Obj(
            "schema", Schema, "version", Version, "scene", editor.gameObject.scene.name,
            "ground_y", R(groundY), "exit_radius", R(ExitRadiusM),
            "nodes", world.Select(p => (object)P(p)).ToList(),
            "spawns", Enumerable.Range(0, nodes.Count).Where(i => nodes[i].isSpawnPoint).Cast<object>().ToList(),
            "exits", Enumerable.Range(0, nodes.Count).Where(i => nodes[i].isDeadEnd).Cast<object>().ToList(),
            "lanes", laneOut,
            "lights", lights);
        AddCamera(graph, editor, groundY);
        return graph;
    }

    /// <summary>The same camera block as the camera lane layout (camera, image size and ground calibration),
    /// in full 3D Unity coordinates. Skipped with a warning when the scene has no usable perspective camera.</summary>
    private static void AddCamera(Dictionary<string, object> graph, LaneEditor editor, float groundY)
    {
        Camera camera = CameraLaneExport.ResolveCamera(editor);
        int width = editor.exportImageSize.x, height = editor.exportImageSize.y;
        if (camera == null || camera.orthographic || width <= 0 || height <= 0)
        {
            Debug.LogWarning("Lane graph exported without camera data: assign a perspective Export Camera and a positive image size on the Lane Editor.", editor);
            return;
        }
        var projection = new FeedProjection(camera, width, height);
        var calibration = CameraLaneExport.GroundCalibration(projection, groundY);
        graph["image"] = TrafficJson.Obj("width", width, "height", height, "coordinates", "normalized, x right, y down");
        graph["camera"] = CameraLaneExport.CameraOut(camera, projection);
        graph["image_points"] = calibration.imagePoints;
        graph["world_points"] = calibration.worldPoints;
    }

    public static void Write(string path, Dictionary<string, object> graph)
    {
        Directory.CreateDirectory(Path.GetDirectoryName(path));
        File.WriteAllText(path, TrafficJson.Encode(graph));
    }

    private static double R(float value) => Math.Round(value, 3) + 0.0; // + 0.0 turns -0 into 0.
    private static double[] P(Vector3 p) => new[] { R(p.x), R(p.z) };
}
