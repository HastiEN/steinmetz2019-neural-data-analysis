function final_audit_rrr_phase2()
% Fit without each tested group and preserve residuals; even trials untouched.
root=fileparts(fileparts(mfilename('fullpath')));base=fullfile(root,'data','processed','final_audit');
addpath(fullfile(root,'references','glmnet_matlab'));
bases=load(fullfile(base,'rrr_exclusion_bases.mat'));
opts=glmnetSet(struct('alpha',.5,'lambda',.5));
folders=dir(fullfile(base,'*','kernel_bank.mat'));groups={'Choice','Action','ContraVision','IpsiVision'};
for si=1:numel(folders)
 folder=folders(si).folder;d=load(fullfile(folder,'kernel_bank.mat'));
 f=load(fullfile(folder,'rrr_full.mat'));good=logical(f.predictable(:));Y=double(d.Y(:,good));
 odd=logical(d.discovery(:));
 for gi=1:numel(groups)
  name=groups{gi};target=fullfile(folder,['rrr_residual_' name '.mat']);if exist(target,'file');continue;end
  tic;keep=bases.(['keep_' name])+1;B=bases.(['Bno_' name]);
  Z=full(d.A(:,keep)*B);ztr=Z(odd,:);Wno=zeros(size(B,2),size(Y,2));
  for j=1:size(Y,2)
   fit=glmnet(ztr,Y(odd,j),'gaussian',opts);coef=full(glmnetCoef(fit,.5));Wno(:,j)=coef(2:end);
  end
  R=single(Y-Z*Wno);cluster_ids=d.cluster_ids(good);original_ids=d.original_ids(good);
  save(target,'R','Wno','cluster_ids','original_ids','-v7');
  fprintf('%d/%d %s %s: %d neurons %.1fs\n',si,numel(folders),folder,name,size(Y,2),toc);
 end
end
end
