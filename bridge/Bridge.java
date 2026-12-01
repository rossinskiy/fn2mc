import com.google.gson.Gson;
import com.zigythebird.playeranimcore.animation.Animation;
import com.zigythebird.playeranimcore.animation.AnimationData;
import com.zigythebird.playeranimcore.animation.ExtraAnimationData;
import com.zigythebird.playeranimcore.animation.HumanoidAnimationController;
import com.zigythebird.playeranimcore.animation.RawAnimation;
import com.zigythebird.playeranimcore.bones.PlayerAnimBone;
import com.zigythebird.playeranimcore.enums.PlayState;
import com.zigythebird.playeranimcore.molang.MolangLoader;
import io.github.kosmx.emotes.server.serializer.type.impl.BinaryFormat;
import io.github.kosmx.emotes.server.serializer.type.impl.JsonEmoteWrapper;
import java.io.BufferedOutputStream;
import java.io.DataOutputStream;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.List;
import java.util.Map;

public class Bridge {
    static final List<String> BONES = List.of("body", "torso", "head",
            "left_arm", "right_arm", "left_leg", "right_leg");

    static Animation read(Path path) throws Exception {
        String name = path.getFileName().toString();
        try (var stream = Files.newInputStream(path)) {
            var animations = name.toLowerCase(java.util.Locale.ROOT).endsWith(".emotecraft")
                    ? new BinaryFormat().read(stream, name)
                    : new JsonEmoteWrapper().read(stream, name);
            if (animations.size() != 1) {
                throw new IllegalArgumentException("Expected exactly one animation in " + name);
            }
            return animations.values().iterator().next();
        }
    }

    static void sample(Animation animation, Path target, int subdivision) throws Exception {
        float length = animation.length();
        if (!Float.isFinite(length) || length < 0 || length > 72000) {
            throw new IllegalArgumentException("Preview supports animations up to one hour.");
        }
        int count = Math.max(2, (int) Math.ceil(length * subdivision) + 1);
        var controller = new HumanoidAnimationController((a, b, c) -> PlayState.STOP, MolangLoader::createNewEngine);
        controller.triggerAnimation(RawAnimation.begin().then(animation, Animation.LoopType.PLAY_ONCE));
        try (var output = new DataOutputStream(new BufferedOutputStream(Files.newOutputStream(target)))) {
            output.writeInt(count);
            var tickData = new AnimationData(0, 0, false);
            int wholeTick = 0;
            for (int index = 0; index < count; index++) {
                // The last loop boundary belongs to the next cycle. Take its left limit.
                float tick = Math.min(index / (float) subdivision, Math.max(0, Math.nextDown(length)));
                while (wholeTick < (int) tick) {
                    controller.tick(tickData);
                    wholeTick++;
                }
                controller.setupAnim(new AnimationData(0, tick - wholeTick, false));
                for (String name : BONES) {
                    PlayerAnimBone bone = controller.get3DTransform(name);
                    output.writeFloat(bone.rotation.x);
                    output.writeFloat(bone.rotation.y);
                    output.writeFloat(bone.rotation.z);
                    output.writeFloat(bone.position.x);
                    output.writeFloat(bone.position.y);
                    output.writeFloat(bone.position.z);
                    output.writeFloat(bone.scale.x);
                    output.writeFloat(bone.scale.y);
                    output.writeFloat(bone.scale.z);
                    output.writeFloat(bone.bend);
                }
            }
        }
    }

    public static void main(String[] args) throws Exception {
        Animation animation = read(Path.of(args[1]));
        switch (args[0]) {
            case "native" -> {
                Path target = Path.of(args[2]);
                try (var out = Files.newOutputStream(target)) {
                    new BinaryFormat().write(animation, out, target.getFileName().toString());
                }
                animation = read(target);
            }
            case "sample" -> sample(animation, Path.of(args[2]), Integer.parseInt(args[3]));
            case "inspect" -> { }
            default -> throw new IllegalArgumentException("Unknown bridge command " + args[0]);
        }
        System.out.println(new Gson().toJson(Map.of(
                "name", animation.getNameOrId(),
                "ticks", animation.length(),
                "endTick", animation.data().data().getOrDefault(ExtraAnimationData.END_TICK_KEY, animation.length()),
                "returnTick", animation.loopType().restartFromTick(null, animation),
                "loop", animation.loopType().shouldPlayAgain(null, animation),
                "bones", animation.boneAnimations().keySet())));
    }
}
