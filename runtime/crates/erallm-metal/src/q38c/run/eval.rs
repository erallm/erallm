use super::*;

impl Model {
    pub(crate) fn enc_a(&self, e: &ComputeCommandEncoderRef, i: usize) {
        let en = Enc::new(e, &self.k);
        en.embed(&self.s, &self.hd, i);
        en.layer(&self.s, &self.layers[0], i, i % nslot());
    }
    /// layers 1.. (+ head when `head`: argmax -> toks[i+1]; `logits`: dense logits to s.lg instead)
    pub(crate) fn enc_b(&self, e: &ComputeCommandEncoderRef, i: usize, head: bool, logits: bool) {
        let en = Enc::new(e, &self.k);
        for ly in &self.layers[1..] {
            en.layer(&self.s, ly, i, i % nslot());
        }
        if head || logits {
            en.mixer(&self.s, &self.hd);
            if logits {
                en.logits(&self.s, &self.hd);
            } else if let Some(l) = &self.lmh {
                l.encode(e, &self.s.mixed, 0, &self.s.toks, 4 * (i as u64 + 1));
            } else {
                en.logits(&self.s, &self.hd);
                en.argmax(&self.s, i + 1);
            }
        }
    }
}
