"""旧入口转发：mask 开关的验证已并入 ``test_modalities.py``。

``data.train_mask`` / ``data.eval_mask`` 已被 ``data.modalities`` 取代，本文件保留仅为让
``python _tmp_verify/test_mask_flags.py`` 这类旧调用仍然可用，本身不含断言。

用法::

    conda activate rtmri
    python _tmp_verify/test_mask_flags.py
"""

from _tmp_verify.test_modalities import main

if __name__ == "__main__":
    main()
