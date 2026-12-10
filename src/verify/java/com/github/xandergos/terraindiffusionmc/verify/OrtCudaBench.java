package com.github.xandergos.terraindiffusionmc.verify;

// Benchmarks ONNX Runtime CUDA on the shapes the pipeline uses (the baseline the Vulkan backend is compared to).
// Not part of the mod: ./gradlew ortBench -PortArgs=<dir with *_model.onnx>
// (onnxruntime_gpu 1.32 needs CUDA 13 + cuDNN 9 on the system).
import ai.onnxruntime.*;
import ai.onnxruntime.providers.OrtCUDAProviderOptions;
import java.nio.FloatBuffer;
import java.util.*;
public class OrtCudaBench {
  public static void main(String[] a) throws Exception {
    OrtEnvironment env = OrtEnvironment.getEnvironment(OrtLoggingLevel.ORT_LOGGING_LEVEL_ERROR);
    String dir = a[0];
    Object[][] cases = {{"coarse",new long[]{1,11,64,64},5,0},{"base",new long[]{1,5,64,64},1,58},{"base",new long[]{2,5,64,64},1,58},{"base",new long[]{3,5,64,64},1,58},{"base",new long[]{4,5,64,64},1,58},{"decoder",new long[]{1,5,256,256},0,0}};
    for (Object[] cs : cases) {
      String n=(String)cs[0]; long[] sh=(long[])cs[1]; int nc=(Integer)cs[2], cd=(Integer)cs[3]; int B=(int)sh[0];
      OrtSession.SessionOptions o = new OrtSession.SessionOptions();
      o.setOptimizationLevel(OrtSession.SessionOptions.OptLevel.ALL_OPT);
      OrtCUDAProviderOptions c = new OrtCUDAProviderOptions(0);
      c.add("arena_extend_strategy","kSameAsRequested"); c.add("cudnn_conv_algo_search","HEURISTIC"); c.add("do_copy_in_default_stream","1");
      o.addCUDA(c);
      try (OrtSession s = env.createSession(dir + "/" + n + "_model.onnx", o)) {
        Map<String,OnnxTensor> feed = new LinkedHashMap<>();
        Random r=new Random(1);
        int sz=1; for(long d:sh) sz*=d; float[] x=new float[sz]; for(int i=0;i<sz;i++) x[i]=(float)r.nextGaussian();
        feed.put("x", OnnxTensor.createTensor(env, FloatBuffer.wrap(x), sh));
        float[] nl=new float[B]; Arrays.fill(nl,0.8f);
        feed.put("noise_labels", OnnxTensor.createTensor(env, FloatBuffer.wrap(nl), new long[]{B}));
        for(int i=0;i<nc;i++){ long[] csh = cd>0? new long[]{B,cd}: new long[]{B}; float[] cv=new float[cd>0?B*cd:B]; feed.put("cond_"+i, OnnxTensor.createTensor(env, FloatBuffer.wrap(cv), csh)); }
        for(int k=0;k<5;k++) try (var res=s.run(feed)) {}
        int it=20; long t=System.nanoTime();
        for(int k=0;k<it;k++) try (var res=s.run(feed)) { ((OnnxTensor)res.get(0)).getFloatBuffer(); }
        System.out.printf("CUDA %-8s %s : %.2f ms/run%n", n, Arrays.toString(sh), (System.nanoTime()-t)/1e6/it);
      }
    }
  }
}
